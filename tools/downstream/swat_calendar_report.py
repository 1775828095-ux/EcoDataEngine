"""Publish only complete five-arm comparisons, with a ledger of all 30 cases."""
from pathlib import Path
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd

from swat_arms import ARMS
from swat_replay_flow import REFERENCE
from swat_results import gauge_observations, metrics
from swat_native import digest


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
    linked = zones.loc[zones.connected == 1].groupby('huc')
    exposure = pd.DataFrame({
        'expected_changes':zones.groupby('huc').changed_days.sum(),
        'expected_upstream':linked.changed_days.sum(),
        'upstream_aux_amount_days':linked.aux_amount_days.sum(),
        'upstream_reference_days':linked.proxy_n.sum()})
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
    rows['delta_upstream_proxy_rmse_mm'] = (
        rows.proxy_rmse_delivered - rows.proxy_rmse_single).where(rows.zone_days > 0)
    return rows[['huc','site','changed_rain_days','upstream_changes','upstream_aux_amount_days',
                 'upstream_reference_days','delta_upstream_proxy_rmse_mm','changed_flow_days',
                 'delta_rmse','result','delta_abs_peak','delta_abs_lag']]


def export(work, year, output):
    cohort = pd.read_csv(REFERENCE/'cases.csv', dtype=str)
    if len(cohort) != 30 or cohort.huc8.nunique() != 30 or cohort.station_id.nunique() != 30:
        raise ValueError("Unexpected cohort")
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
    pd.DataFrame(status).to_csv(output/'cases.csv',index=False)
    if not scores:
        raise ValueError("No complete comparison yet")
    table = pd.concat(scores,ignore_index=True)
    table.to_csv(output/'scores.csv', index=False)
    pd.concat(checks, ignore_index=True).to_csv(output/'receipts.csv', index=False)
    rows=[]
    for h, group in table.groupby('huc'):
        index = group.set_index('arm')
        chosen = index.loc['delivered']
        for arm in ARMS[:-1]:
            ref = index.loc[arm]
            diff = chosen.rmse-ref.rmse
            rows.append(dict(huc=h, site=chosen.site, control=arm, upstream_days=chosen.upstream_changes,
                delta_rmse=diff, result='tie' if abs(diff)<1e-9 else 'better' if diff<0 else 'worse',
                delta_abs_peak=abs(chosen.peak_error_m3s)-abs(ref.peak_error_m3s),
                delta_abs_lag=abs(chosen.peak_lag_days)-abs(ref.peak_lag_days)))
    comparisons = pd.DataFrame(rows)
    summary = review_summary(year, status, comparisons)
    weather = work.parent/'audit'/str(year)
    if weather.exists():
        if json.loads((weather/'summary.json').read_bytes())['year'] != year:
            raise ValueError('Wrong precipitation year')
        linked = link_weather(table, comparisons,
                              pd.read_csv(weather/'zone_audit.csv', dtype={'huc':str,'zone':str}),
                              pd.read_csv(weather/'upstream_proxy.csv', dtype={'huc':str}))
        linked.to_csv(output/'rain_vs_flow.csv', index=False)
    (output/'flow_review.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf8')
    comparisons.to_csv(output/'comparisons.csv',index=False)
    print(pd.crosstab(comparisons.control,comparisons.result))
    draw(comparisons,series,year,output)


def draw(comparisons,series,year,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = comparisons.pivot(index='huc',columns='control',values='delta_rmse').sort_values('single')
    examples = list(dict.fromkeys([metrics.index[0],metrics.index[-1]]))
    fig, ax = plt.subplots(1+len(examples),1,figsize=(11,3.2*(1+len(examples))),layout='constrained')
    colors = {'single':'#314869','fixed':'#d97706','uniform':'#875ead',
              'candidate':'#81a8c9','delivered':'#007754','observed':'#212121'}
    for arm, offset in [('single',-.16),('fixed',.16)]:
        ax[0].bar(np.arange(len(metrics))+offset,metrics[arm],width=.32,color=colors[arm],label='vs '+arm)
    ax[0].axhline(0,color='grey',lw=.7)
    ax[0].set_xticks(range(len(metrics)),metrics.index,rotation=45,ha='right')
    ax[0].set_title(f'SWAT+  /  {year}   ·   {len(metrics)} verified basins of 30   ·   lower is better',loc='left')
    ax[0].set_ylabel('Delivery − control RMSE (m³/s)')
    for panel,h in zip(ax[1:],examples):
        frame=series[h]
        for col in [*ARMS,'observed']:
            panel.plot(frame.index,frame[col],label=col,color=colors[col],lw=1.2,
                       ls=':' if col=='observed' else '--' if col=='single' else '-')
        panel.set_title(f'HUC8 {h}  /  observed gaps left blank',loc='left')
        panel.set_ylabel('Flow (m³/s)')
    for panel in ax:
        panel.legend(ncol=6,frameon=False,fontsize=8)
        panel.spines[['right','top']].set_visible(False)
    fig.savefig(output/'flow.png',dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('year',type=int,choices=(2014,2019))
    p.add_argument('output',type=Path)
    export(**vars(p.parse_args()))
