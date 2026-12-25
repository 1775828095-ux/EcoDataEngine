"""Publish only complete five-arm comparisons, with a ledger of all 30 cases."""
from pathlib import Path
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd

from swat_arms import ARMS
from swat_replay_flow import REFERENCE
from swat_results import metrics
from swat_native import digest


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
        if (not audit.exit.eq(0).all() or not audit.policy_sha256.eq(lock['policy']).all()
                or not audit.observations_sha256.eq(digest(work/'usgs'/f'{r.station_id}.{year}.csv')).all()
                or not df.max_rain_error_mm.le(.00051).all()):
            raise ValueError('Unverified solve or weather')
        values = pd.read_csv(folder/'pairs.csv', index_col='date', parse_dates=['date'])
        if (not values.index.equals(pd.date_range(f'{year}-01-01', f'{year}-12-31'))
                or not values.eligible.eq(values.observed.notna().astype(int)).all()):
            raise ValueError('Invalid paired observations')
        active = values.loc[values.eligible == 1]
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
