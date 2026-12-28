"""Publish only complete five-arm comparisons, with a ledger of all 30 cases."""
from pathlib import Path
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd

from swat_arms import ARMS
from swat_replay_flow import REFERENCE
from swat_calendar import same_columns
from swat_results import gauge_observations, metrics, score_basin
from swat_native import ENGINE, digest


def check_pairs(values, raw, site, year):
    """An internally consistent comparison must also match the frozen reference."""
    dates = pd.date_range(f'{year}-01-01', f'{year}-12-31')
    obs = gauge_observations(raw, site, dates)
    if (not values.index.equals(dates)
            or not np.array_equal(values.eligible, obs.eligible)
            or not np.isfinite(values[list(ARMS)].to_numpy()).all()):
        raise ValueError('Invalid dates, eligibility or model series')
    expected = obs.flow_m3s.where(obs.eligible == 1)
    if not np.allclose(values.observed, expected, rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError('Changed gauge values')
    return values.loc[values.eligible == 1]


def review_summary(year, ledger, comparisons):
    """Count each complete basin once per comparator. No estimate for pending basins."""
    status = pd.DataFrame(ledger)
    done = status.loc[status.status == 'verified']
    summary = dict(year=year, enrolled=len(status), verified=len(done),
                   paired_days=int(done.paired_days.sum()),
                   status={k:int(n) for k,n in status.status.value_counts().items()}, controls={})
    for arm in ARMS[:-1]:
        paired = comparisons.loc[comparisons.control == arm]
        if len(paired) != len(done) or set(paired.huc) != set(done.huc):
            raise ValueError('Missing or duplicate comparator')
        delta = paired.delta_rmse
        gain = paired.result == 'better'
        summary['controls'][arm] = {
            **{k:int((paired.result == k).sum()) for k in ('better','tie','worse')},
            'min_delta_rmse_m3s':float(delta.min()), 'max_delta_rmse_m3s':float(delta.max()),
            'rmse_better_but_peak_worse':int((gain & (paired.delta_abs_peak > 1e-9)).sum())}
    return summary


def link_weather(table, comparisons, zones, proxy):
    """Join only by basin within the same registered year, checking model-side counts."""
    if zones.duplicated(['huc','zone']).any() or not zones.connected.isin([0,1]).all():
        raise ValueError('Ambiguous precipitation zones')
    active = zones.loc[zones.connected == 1]
    linked = active.groupby('huc')
    changed = active.loc[active.changed_days.gt(0)]
    exposure = pd.DataFrame({
        'expected_changes':zones.groupby('huc').changed_days.sum(),
        'expected_upstream':linked.changed_days.sum(),
        'upstream_aux_amount_days':linked.aux_amount_days.sum(),
        'upstream_reference_days':linked.proxy_n.sum()})
    counts = ['upstream_changed_zones','upstream_changed_zones_missing_proxy']
    exposure[counts[0]] = changed.groupby('huc').size()
    exposure[counts[1]] = changed.loc[changed.proxy_n.eq(0)].groupby('huc').size()
    exposure[counts] = exposure[counts].fillna(0).astype(int)
    cols = ['huc','site','changed_rain_days','upstream_changes','changed_flow_days']
    rows = table.loc[table.arm == 'delivered',cols]
    selected = comparisons.loc[comparisons.control == 'single'].drop(columns='control')
    rows = rows.merge(selected, on=['huc','site'], how='left', validate='one_to_one')
    rows = rows.join(exposure, on='huc', validate='one_to_one')
    rows = rows.merge(proxy, on='huc', how='left', validate='one_to_one')
    if (not rows.changed_rain_days.eq(rows.expected_changes).all()
            or not rows.upstream_changes.eq(rows.expected_upstream).all()
            or not rows.upstream_changes.eq(rows.upstream_days).all()
            or not rows.zone_days.eq(rows.upstream_reference_days).all()):
        raise ValueError('Inconsistent weather and flow cohorts')
    # Unchanged neighbors may have a complete reference while every edited
    # upstream zone has none. Their zero cannot certify a tie for the edits.
    supported = rows.upstream_changed_zones.gt(rows.upstream_changed_zones_missing_proxy)
    available = rows.zone_days.gt(0) & (rows.upstream_changes.eq(0) | supported)
    rows['delta_upstream_proxy_rmse_mm'] = (
        rows.proxy_rmse_delivered - rows.proxy_rmse_single).where(available)
    return rows[['huc','site','changed_rain_days','upstream_changes','upstream_aux_amount_days',
                 'upstream_reference_days',*counts,'delta_upstream_proxy_rmse_mm','changed_flow_days',
                 'delta_rmse','result','delta_abs_peak','delta_abs_lag']]


def verify_native(archive, work, huc, lock, scores, audit):
    """Recompute from native files without rewriting pairs or the source archive."""
    where = work/'swat'/huc
    old = archive/'swat'/huc
    year = lock['year']
    if lock['baseline'] != digest(archive/'basins'/(huc+'.zip')):
        raise ValueError('Changed original basin archive')
    plans = json.loads((where/'policy/decisions.json').read_bytes())
    if not plans or any(p['application_year'] != year for p in plans.values()):
        raise ValueError('Wrong evaluation year')
    reused = same_columns(old, where, plans) if year == 2019 else set()
    if (sorted(reused) != lock['controls']
            or not audit.previous_verified_control.equals(audit.arm.isin(reused))):
        raise ValueError('Unverified control reuse')
    controls = {arm:old for arm in reused}
    results, receipts = score_basin(work, huc, lock['binding'], year=year,
                                    verified_controls=controls, verify_pairs=True)
    pd.testing.assert_frame_equal(pd.DataFrame(results), scores, atol=1e-9, rtol=1e-9)
    records = pd.DataFrame(receipts)
    pd.testing.assert_frame_equal(records, audit[records.columns])
    for row in records.itertuples():
        folder = controls.get(row.arm, where)
        log = (folder/(row.run+'.log')).read_bytes()
        completion = (folder/row.run/'success.fin').read_bytes()
        if row.engine_sha256 != ENGINE or any(
                b'successfully completed' not in text.lower() for text in (log, completion)):
            raise ValueError('Unexpected engine or incomplete native log')


def export(work, year, output, archive=None, *, hucs=None):
    cohort = pd.read_csv(REFERENCE/'cases.csv', dtype=str)
    if len(cohort) != 30 or cohort.huc8.nunique() != 30 or cohort.station_id.nunique() != 30:
        raise ValueError("Unexpected cohort")
    if hucs is not None:
        if not hucs or len(set(hucs)) != len(hucs) or not set(hucs) <= set(cohort.huc8):
            raise ValueError("Invalid diagnostic subset")
        cohort = cohort.loc[cohort.huc8.isin(hucs)]
    scores, checks, status, series = [], [], [], {}
    for r in cohort.itertuples():
        h = r.huc8
        folder = work/'swat'/h
        line = dict(huc=h, site=r.station_id, year=year, status='pending')
        status.append(line)
        if year != 2019 and not (work/'usgs'/(r.station_id+'.manifest.json')).exists():
            line.update(status='no_verified_gauge_series')
            continue
        if not (folder/'flow.csv').is_file():
            continue
        lock = json.loads((folder/'flow-input.json').read_bytes())
        if (lock['year'] != year or lock['policy'] != digest(folder/'policy/decisions.json')
                or lock['binding'] != [r.station_id, int(r.comid), int(r.channel)]):
            raise ValueError('Weather or gauge binding changed')
        df, audit = [pd.read_csv(folder/(name+'.csv'),dtype={'huc':str,'site':str})
                     for name in ('flow','model_audit')]
        for table in (df,audit):
            if (list(table.arm) != list(ARMS) or not table.huc.eq(h).all()
                    or not table.site.eq(r.station_id).all()):
                raise ValueError('Missing or misbound model arm')
        if (not audit.channel.eq(int(r.channel)).all() or not audit.comid.eq(int(r.comid)).all()
                or not audit.run.equals(df.run) or audit.engine_sha256.nunique(dropna=False) != 1
                or audit.engine_sha256.isna().any() or not audit.exit.eq(0).all()
                or not audit.policy_sha256.eq(lock['policy']).all()
                or not audit.observations_sha256.eq(digest(work/'usgs'/f'{r.station_id}.{year}.csv')).all()
                or not df.max_rain_error_mm.le(.00051).all()):
            raise ValueError('Unverified solve or weather')
        if archive is not None:
            verify_native(archive, work, h, lock, df, audit)
            print(year, h, 'native files and pairs verified', flush=True)
        values = pd.read_csv(folder/'pairs.csv', index_col='date', parse_dates=['date'])
        active = check_pairs(values, work/'usgs'/f'{r.station_id}.{year}.csv', r.station_id, year)
        for row in df.itertuples():
            m = metrics(active.observed, active[row.arm])
            for key in ['n','nse','kge','pbias','rmse','peak_error_m3s','peak_lag_days']:
                np.testing.assert_allclose(m[key],getattr(row,key),atol=1e-9,rtol=1e-9)
        scores.append(df)
        checks.append(audit)
        series[h] = values
        line.update(status='verified', paired_days=len(active))
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(status).to_csv(output/'cases.csv',index=False,float_format='%.0f',lineterminator='\n')
    if not scores:
        raise ValueError("No complete comparison yet")
    table = pd.concat(scores,ignore_index=True)
    table.to_csv(output/'scores.csv', index=False,lineterminator='\n')
    pd.concat(checks, ignore_index=True).to_csv(output/'receipts.csv', index=False,lineterminator='\n')
    rows=[]
    for h, group in table.groupby('huc'):
        index = group.set_index('arm')
        chosen = index.loc['delivered']
        for arm in ARMS[:-1]:
            ref = index.loc[arm]
            diff = chosen.rmse-ref.rmse
            rows.append(dict(huc=h, site=chosen.site, control=arm, upstream_days=chosen.upstream_changes,
                delta_rmse=diff, result='tie' if abs(diff)<1e-9 else 'better' if diff<0 else 'worse',
                delta_nse=chosen.nse-ref.nse, delta_kge=chosen.kge-ref.kge,
                delta_abs_pbias_pp=abs(chosen.pbias)-abs(ref.pbias),
                delta_abs_peak=abs(chosen.peak_error_m3s)-abs(ref.peak_error_m3s),
                delta_abs_lag=abs(chosen.peak_lag_days)-abs(ref.peak_lag_days)))
    comparisons = pd.DataFrame(rows)
    summary = review_summary(year, status, comparisons)
    if archive is not None:
        summary['native_rechecked_arms'] = len(table)
        runs = pd.concat(checks, ignore_index=True)
        previous = runs.previous_verified_control
        summary['previous_control_arms'] = int(previous.sum())
        summary['unique_native_runs'] = len(runs.drop_duplicates(['huc','previous_verified_control','run']))
        summary['unique_current_runs'] = len(runs.loc[~previous].drop_duplicates(['huc','run']))
    weather = work.parent/'audit'/str(year)
    if weather.exists():
        if json.loads((weather/'summary.json').read_bytes())['year'] != year:
            raise ValueError('Wrong precipitation year')
        linked = link_weather(table, comparisons,
                              pd.read_csv(weather/'zone_audit.csv', dtype={'huc':str,'zone':str}),
                              pd.read_csv(weather/'upstream_proxy.csv', dtype={'huc':str}))
        linked.to_csv(output/'rain_vs_flow.csv', index=False,lineterminator='\n')
    (output/'flow_review.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n',
                                           encoding='utf8',newline='\n')
    comparisons.to_csv(output/'comparisons.csv',index=False,lineterminator='\n')
    print(pd.crosstab(comparisons.control,comparisons.result))
    draw(comparisons,series,year,output,enrolled=len(cohort))


def draw(comparisons,series,year,output,*,enrolled=30):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    deltas = comparisons.pivot(index='huc',columns='control',values='delta_rmse').sort_values('single')
    examples = list(dict.fromkeys([deltas.index[0],deltas.index[-1]]))
    colors = {'single':'#345681','fixed':'#cc7923','uniform':'#855997',
              'candidate':'#729fad','delivered':'#00846b','observed':'#242425'}
    fig = plt.figure(figsize=(13, 4.1+3.5*len(examples)), layout='constrained')
    grid = fig.add_gridspec(1+len(examples),2)
    fig.suptitle(f'SWAT+   /   {year}      ·      {len(deltas)} of {enrolled} basins verified      ·      '
                 'Daily discharge RMSE, delivery minus control', fontsize=14)
    for i, arm in enumerate(('single','fixed')):
        ax = fig.add_subplot(grid[0,i])
        values = deltas[arm]
        ax.bar(np.arange(len(values)),values,color=np.where(values.lt(0),'#00846b','#bd532c'))
        ax.axhline(0,color='#516073',lw=.8)
        ax.set_xticks(range(len(values)),values.index,rotation=90,fontsize=8)
        ax.set_ylabel('RMSE change (m³/s)')
        ax.set_title('Single source' if i == 0 else 'Fixed 50:50 blend',loc='left',fontsize=11)
        ax.margins(x=.015)
        ax.grid(axis='y',alpha=.2)
    for i,h in enumerate(examples,1):
        sub = grid[i,:].subgridspec(2,1,height_ratios=(3,1),hspace=.04)
        top = fig.add_subplot(sub[0])
        bottom = fig.add_subplot(sub[1], sharex=top)
        frame = series[h]
        for col in [*ARMS,'observed']:
            top.plot(frame.index,frame[col],label=col,color=colors[col],lw=1.2,
                     ls=':' if col=='observed' else '--' if col=='single' else '-')
        top.set_title(f'HUC8 {h}    /    ΔRMSE vs single {deltas.loc[h,"single"]:+.5f} m³/s'
                      '    /    Gaps in observations left blank',loc='left',fontsize=11)
        top.legend(ncol=6,frameon=False,fontsize=8,loc='upper right')
        top.set_ylim(0, frame[[*ARMS,'observed']].max().max()*1.25)
        top.set_ylabel('Flow (m³/s)')
        top.tick_params(labelbottom=False)
        bottom.axhline(0,color='#516073',lw=.75)
        bottom.plot(frame.index,frame.delivered-frame.single,color=colors['delivered'],lw=1)
        bottom.set_ylabel('Delivery − single\n(m³/s)',fontsize=9)
        bottom.xaxis.set_major_locator(mdates.MonthLocator())
        bottom.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        bottom.set_xlim(frame.index[[0,-1]])
    for ax in fig.axes:
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(output/'flow.png',dpi=210)
    plt.close(fig)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('year',type=int,choices=(2014,2019))
    p.add_argument('output',type=Path)
    p.add_argument('--archive', type=Path, help='Also re-read native outputs and verify controls against this original archive')
    export(**vars(p.parse_args()))
