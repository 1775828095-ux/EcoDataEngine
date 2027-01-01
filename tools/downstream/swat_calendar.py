"""Replay the frozen 2019 cohort or an earlier independent evaluation year.

The cohort cannot be changed by the observed scores. Source data and all
generated simulations stay in separate directories. Only reuse identical
weather series after validating the original inputs, model and readback.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import shutil
import time

import pandas as pd

from swat_arms import ARMS, run
from swat_expand import targets
from swat_native import digest
from swat_replay_flow import REFERENCE
from swat_results import score_basin, read_run
from swat_weather import BASINS


def freeze_reference(data, work, row, year):
    """Use the same reach. Require a new archived USGS series for another year."""
    huc, site = row['huc8'], row['station_id']
    old = data/'usgs'/(site+'.2019.reach.json')
    meta = json.loads(old.read_bytes())
    if (meta['station_id'] != site or meta['huc8'] != huc or meta['external_recalls']
            or meta['sha256'][huc+'.zip'] != digest(data/'basins'/(huc+'.zip'))):
        raise ValueError('Invalid gauge, archive or upstream boundary')
    folder = work/'usgs'
    folder.mkdir(exist_ok=True, parents=True)
    name = f'{site}.{year}.csv'
    if year == 2019:
        archive = data/'usgs'/name
        expected = meta['sha256'][name]
    else:
        archive = folder/(site+'.csv')
        manifest = json.loads((folder/(site+'.manifest.json')).read_bytes())
        if (manifest['station_id'] != site or manifest['start'] != f'{year}-01-01'
                or manifest['end'] != f'{year}-12-31' or manifest['absent_days']
                or manifest['huc'] != meta['station_huc12']
                or manifest['longitude'] != meta['gauge_lon'] or manifest['latitude'] != meta['gauge_lat']
                or manifest['eligible_days'] < 2):
            raise ValueError('Unmatched station or incomplete USGS window')
        for filename, value in manifest['sha256'].items():
            if digest(folder/filename) != value:
                raise ValueError('Changed USGS archive')
        expected = manifest['sha256'][archive.name]
        meta = {k: meta[k] for k in ('station_id','huc8','channel','comid','name','external_recalls',
                                    'station_huc12','gauge_lon','gauge_lat','reachcode')}
        meta.update(year=year, previous_binding_sha256=digest(old), source=manifest['source'],
                    sha256={huc+'.zip':digest(data/'basins'/(huc+'.zip')),name:expected})
    if digest(archive) != expected:
        raise ValueError('USGS record changed')
    shutil.copyfile(archive, folder/name)
    (folder/f'{site}.{year}.reach.json').write_text(json.dumps(meta,indent=2),encoding='utf8')


def same_columns(old, new, plans):
    reuse = set(ARMS)
    for key in plans:
        first, second = (pd.read_csv(base/'policy'/(key+'.csv'),index_col='date') for base in (old,new))
        reuse = {arm for arm in reuse if first[arm].equals(second[arm])}
    if 'single' not in reuse:
        raise ValueError('Different primary rain data')
    return reuse


def run_case(data, work, row, year):
    huc = row['huc8']
    where, old = (base/'swat'/huc for base in (work,data))
    frozen = where/'policy'/'decisions.json'
    if not frozen.exists():
        raise FileNotFoundError(frozen)
    decisions = digest(frozen)
    plans = json.loads(frozen.read_bytes())
    if not plans or any(p['application_year'] != year for p in plans.values()):
        raise ValueError('Mismatched evaluation year')
    bind = row['station_id'], int(row['comid']), int(row['channel'])
    freeze_reference(data,work,row,year)
    inputs = work/'basins'
    inputs.mkdir(exist_ok=True,parents=True)
    archive = huc+'.zip'
    if not (inputs/archive).exists():
        shutil.copyfile(data/'basins'/archive,inputs/archive)
    if digest(inputs/archive) != digest(data/'basins'/archive):
        raise ValueError('Original basin archive changed')
    controls = {}
    if year == 2019:
        controls = {key:old for key in same_columns(old,where,plans)}
        shutil.copyfile(old/'single.json',where/'single.json')
    lock = where/'flow-input.json'
    identity = dict(year=year, binding=list(bind), policy=decisions, controls=sorted(controls),
                    baseline=digest(inputs/archive))
    if lock.exists() and json.loads(lock.read_bytes()) != identity:
        raise ValueError('Frozen plans or original simulation changed')
    lock.write_text(json.dumps(identity),encoding='utf8')
    for arm in ARMS:
        if arm in controls:
            continue
        receipt = where/(arm+'.json')
        if not receipt.exists():
            run(work,huc,arm,binding=bind,extra_outputs=() if huc in BASINS else targets(data,huc),
                year=year,timeout=9000)
        read_run(where,huc,arm,year=year)
    if digest(frozen) != decisions:
        raise ValueError('Policy modified during native solve')
    scores, receipts = score_basin(work,huc,bind,year=year,verified_controls=controls)
    for r in receipts:
        r['previous_verified_control'] = r['arm'] in controls
        r['policy_sha256'] = decisions
    pd.DataFrame(receipts).to_csv(where/'model_audit.csv',index=False)
    pd.DataFrame(scores).to_csv(where/'flow.csv',index=False)
    return huc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('year',type=int,choices=[2014,2019])
    parser.add_argument('--workers',type=int,choices=range(1,7),default=3)
    parser.add_argument('--hucs',nargs='+')
    parser.add_argument('--wait-seconds',type=int,default=0)
    args = parser.parse_args()
    with (REFERENCE/'cases.csv').open(encoding='utf8') as handle:
        cases = {r['huc8']: r for r in csv.DictReader(handle)}
    def order(h):
        return json.loads((args.data/'swat'/h/'single.json').read_bytes())['seconds']
    queue = args.hucs or sorted(cases,key=order)
    if len(set(queue)) != len(queue) or not set(queue) <= cases.keys():
        raise ValueError('Invalid cohort')
    def attempt(h):
        try:
            site = cases[h]['station_id']
            if args.year != 2019 and not (args.work/'usgs'/(site+'.manifest.json')).exists():
                raise ValueError('USGS data unavailable for this site and year')
            end = time.monotonic()+args.wait_seconds
            while time.monotonic()<end and not (args.work/'swat'/h/'policy/decisions.json').exists():
                time.sleep(4)
            run_case(args.data,args.work,cases[h],args.year)
            status = 'PASS'
        except Exception as exc:
            status = f'{type(exc).__name__} {exc}'
        print(h,status,flush=True)
        return status == 'PASS'
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(attempt,queue))
    print('Verified',sum(results),'of',len(queue))
    if not all(results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
