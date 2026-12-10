"""Bounded replay on publisher-supplied input, never executes an uploaded solver.

Usage: python tools/accept_official_model_cases.py NEW_WORK_DIR
Public downloads are freshly fetched by default; --cache DIR accepts only exact
pinned hashes (no network evidence in that mode). Raw intake and explicit
component roundtrips have separate receipts. Does not send data to DeepSeek.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
from time import monotonic, sleep
from unittest.mock import patch
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'examples/ai_round1'
sys.path.insert(0, str(EX))
from independent import surf, wps
from ecodata.desktop import discovery, native_dispatch, service
from ecodata.desktop.file_agent import scan_index
from ecodata.desktop.scan import Scanner

# URL and SHA-256 name the exact source; third column is the receipt identity.
SWAT = 'https://raw.githubusercontent.com/swat-model/swatplus/62.0.0/refdata/Osu_1hru/'
CMAQ = 'https://raw.githubusercontent.com/USEPA/CMAQ/5.5/PREP/bcon/src/profile/'
PROFILE = 'avprofile_cb6r3m_ae7_kmtbr_hemi2016_v53beta2_m3dry_col051_row068.csv'
EPA = 'https://gaftp.epa.gov/aqmg/baker/camx/'
SOURCES = {
    'swat_plus': [('aquifer.aqu', SWAT+'aquifer.aqu', '68deabb4a43b785c66f8aa654a19c235c37bd48c6a4e9995726428d693c40987'), ('initial.aqu', SWAT+'initial.aqu', '00d7b9f3f92f5ead9ef7c85387e953d75202b6c06bac85fb15862366ecc4a044')],
    'wrf': [('wrf_ci.nc', 'https://raw.githubusercontent.com/NCAR/wrf-python/658170d73bd01da03a18147d2eb9bead15c0581f/test/ci_tests/ci_test_file.nc', '14bc3e901c252d8f1ebb230fd2450a8eb8875b8c15230c12de6f3d29177e26d0'),
            ('oisst.nc', 'https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202001/oisst-avhrr-v02r01.20200101.nc','11f1127a120f015a1412d44cccc5c94c364786f1f7b98615914ad5d418615ea4')],
    'cmaq': [(PROFILE, CMAQ+PROFILE, 'f390b4281f28b107e021d1072d72d4d9e262e06c7a7e904b8e924be0f22533f1')],
    'camx': [('CAMx.in',EPA+'2021365.36US3.35.test1_v731.CAMx.in','0027200c2b26276897e4e632e227a284d294de82aa88e7876beabc6f9817c526'),
             ('landuse.nc.gz',EPA+'landuse.211231.36US3.zhang.camx.nc.gz','84218209423c4e23f6f18689335e34f001f965621b6fb7408a4d108a155e9759')],
    'calpuff': [('SMERGE_v5.57.zip','https://www.calpuff.org/calpuff/download/EPA_Files/SMERGE_v5.57.zip','b0617d121adc6120700a915220f7cc9eedcc0aa2cb2e4893765a182522bbedab')],
}

def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(folder, model, cache):
    receipts = []
    for name,url,sha in SOURCES[model]:
        dest = folder/name
        if cache:
            shutil.copyfile(cache/model/name, dest)
        else:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=35) as response, dest.open('wb') as f:
                        while chunk := response.read(262144):
                            if f.tell()+len(chunk) > 8*1024**2:
                                raise ValueError('source exceeds 8 MiB acceptance budget')
                            f.write(chunk)
                    break
                except (TimeoutError,urllib.error.URLError):
                    if attempt==2: raise
                    sleep(1+attempt)
        if digest(dest) != sha:
            raise ValueError(f'{name}: source differs from pinned SHA-256')
        receipts.append(dict(name=name,url=url,bytes=dest.stat().st_size,sha256=sha,via='verified_cache' if cache else 'HTTPS'))
    return receipts

def component_case(model, raw, stage):
    def config(name):
        return json.loads((EX/name).read_text())
    if model == 'swat_plus':
        cfg = config('swat_plus/aquifer/config_official.json')
        lines = (raw/'aquifer.aqu').read_text().splitlines()[1:]
        buf = io.StringIO()
        csv.writer(buf).writerows(s.split() for s in lines if s.strip())
        # A compound component occupies one upload member. A second ZIP layer
        # denotes its contents, not additional top-level project resources.
        payload=io.BytesIO()
        with zipfile.ZipFile(payload,'w') as z:
            z.writestr('source_aquifers.csv',buf.getvalue())
            z.write(raw/'initial.aqu','initial.aqu')
        name,op='aquifers.zip','aquifer_parameters'
        with zipfile.ZipFile(stage/'upload.zip','w') as z:
            z.writestr(name,payload.getvalue())
            z.writestr('request.json',json.dumps(dict(schema='ecodata.model-task.v1',model_id=model,operation=op,input=name,configuration=cfg)))
        return stage/'upload.zip'
    if model == 'cmaq':
        cfg=config('cmaq/bcon_profile/config_official_long.json')
        name,op='profile.csv','bcon_profile'
        header,rows=profile((raw/PROFILE).read_bytes())
        with (stage/name).open('w') as f:
            out=csv.writer(f);out.writerow(['variable','unit','layer','value'])
            for species,(unit,nums) in rows.items():
                out.writerows((species,unit,i,value) for i,value in enumerate(nums,1))
    elif model == 'calpuff':
        name,op='surface.csv','surface_meteorology'
        cfg=config('calpuff/config_reference.json')
        with zipfile.ZipFile(raw/'SMERGE_v5.57.zip') as z:
            member=z.read('SMERGE/surf.dat')
        ref=stage.parent/'surface_reference.dat';ref.write_bytes(member)
        block=surf(ref); rows=[]
        fields=['wind_speed','wind_direction','ceiling','opaque_cover','temperature','relative_humidity','station_pressure','precip_code']
        for i,t in enumerate(block['times']):
            for j,s in enumerate(block['stations']):
                v=block['values'][i,j].copy();v[v==9999]=np.nan
                v[0]*=3.6;v[4]-=273.15;v[6]*=100
                rows.append(dict(zip(fields,v),station_id=s,time=t.replace(tzinfo=timezone(-timedelta(hours=block['timezone_west_hours']))).isoformat()))
        pd.DataFrame(rows).to_csv(stage/name,index=False)
    elif model == 'wrf':
        cfg=config('wrf/config.json')
        name,op='oisst_subset.nc','sst'
        with xr.open_dataset(raw/'oisst.nc') as ds:
            ds[['sst']].sel(lat=slice(30,31),lon=slice(300,301)).to_netcdf(stage/name)
    elif model == 'camx':
        target=stage/'landuse.nc'
        with gzip.open(raw/'landuse.nc.gz') as inp,target.open('wb') as out:
            shutil.copyfileobj(inp,out)
        sha=digest(target)
        with xr.open_dataset(target,decode_times=False) as ds:
            var=next(n for n in ('water',) if n in ds.data_vars)
            prod=ds[[var]].load()
        # Copy an independently downloaded native reference field and bind it to the unmodified
        # target. No perturbation, synthetic observations or skill claim.
        name,op='landuse_product.nc','update_field'
        prod.attrs={'native_reference_sha256':sha}
        prod.to_netcdf(stage/name)
        cfg=dict(target=target.name,target_sha256=sha,variable=var)
    (stage/'request.json').write_text(json.dumps(dict(schema='ecodata.model-task.v1',model_id=model,operation=op,input=name,configuration=cfg)))
    return stage

def profile(data):
    reader=csv.reader(s for s in data.decode('ascii').splitlines() if s.strip() and not s.startswith('#'))
    header=next(reader);rows={}
    for r in reader:
        assert len(r)==len(header) and r[0] not in rows
        rows[r[0]]=(r[1],tuple(Decimal(v) for v in r[2:]))
    return header,rows

def values(model,raw,stage,z):
    def output(suffix):
        matches=[n for n in z.namelist() if n.startswith('components/') and n.endswith(suffix)]
        assert len(matches)==1,(suffix,matches)
        return z.read(matches[0])
    if model=='swat_plus':
        def grid(data):
            h,*rows=[s.split() for s in data.decode('ascii').splitlines()[1:] if s.strip()]
            return h,[(r[:3],list(map(Decimal,r[3:]))) for r in rows]
        rows=grid((raw/'aquifer.aqu').read_bytes());assert rows==grid(output('aquifer.aqu'))
        return dict(aquifers=len(rows[1]),numeric_per_aquifer=len(rows[0])-3)
    if model=='cmaq':
        h,r=profile((raw/PROFILE).read_bytes());assert (h,r)==profile(output('BC_PROFILE_CMAQ55.csv'))
        return dict(variables=len(r),layers=len(h)-2,numeric_values=len(r)*(len(h)-2))
    if model=='calpuff':
        ref=surf(stage.parent/'surface_reference.dat')
        path=stage.parent/'exported_surface.dat';path.write_bytes(output('SURF.DAT'));actual=surf(path)
        for k in ('stations','times','timezone_west_hours'): assert ref[k]==actual[k]
        np.testing.assert_array_equal(ref['values'],actual['values'])
        return dict(stations=len(ref['stations']),hours=len(ref['times']),numeric_values=int(ref['values'].size))
    if model=='wrf':
        member=next(n for n in z.namelist() if n.startswith('components/') and 'SST' in n and not n.endswith('json'))
        path=stage.parent/'wps_surface';path.write_bytes(z.read(member));actual=wps(path)
        with xr.open_dataset(raw/'oisst.nc') as ds: original=ds.sst.sel(lat=slice(30,31),lon=slice(300,301)).squeeze()
        assert actual['unit']=='K' and actual['field']=='SST'
        np.testing.assert_allclose(actual['values'],original+273.15,rtol=0,atol=3.1e-5)
        np.testing.assert_allclose(actual['projection'][:4],[original.lat[0],original.lon[0],*map(float,[original.lat[1]-original.lat[0],original.lon[1]-original.lon[0]])],atol=1e-5)
        return dict(wps_version=5,shape=list(actual['values'].shape),max_abs_error_K=float(np.abs(actual['values']-original.values-273.15).max()))
    if model=='camx':
        path=stage.parent/'written_landuse.nc';path.write_bytes(output('native_updated.nc'))
        with xr.open_dataset(stage/'landuse.nc',decode_times=False) as expected,xr.open_dataset(path,decode_times=False) as actual:
            xr.testing.assert_identical(actual,expected)
            return dict(all_fields_preserved=list(actual.data_vars),shape=dict(actual.sizes),identity_writeback=True)

def qt_conversion(model, source, raw, stage, here):
    """Drive the shipped widgets. Only replace the OS save-file picker."""
    from ecodata.desktop.__main__ import Window, QApplication, QFileDialog
    app=QApplication.instance() or QApplication([])
    w=Window();w.show()
    def wait():
        start=monotonic()
        while w.thread is not None:
            app.processEvents()
            if monotonic()-start>90: raise TimeoutError('desktop worker >90s')
            sleep(.01)
        app.processEvents()
        if w.statusBar().currentMessage()=='操作未完成':
            raise RuntimeError(str(w.current_issues[-2:]))
    try:
        w.conversion_only.setChecked(True)
        w.set_decision_model(model);w.path.setText(str(source))
        w.start_button.click();wait()
        assert w.scan is not None and w.search_button.isEnabled()
        w.search_button.click();wait()
        assert w.result and w.result['manifest']['status']=='COMPONENT_EXPORTED' and w.export_button.isEnabled(),w.current_issues[-2:]
        dest=here/'qt_download.zip'
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(dest),'ZIP (*.zip)')):
            w.export_button.click();wait()
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None
            checked=values(model,raw,stage,z)
        return dict(buttons=['start','continue','download'],native_file_picker='test-supplied path',
                    bytes=dest.stat().st_size,sha256=digest(dest),independent_readback=checked)
    finally:
        w.close();app.processEvents()


def model_run(model,root,cache,qt=False):
    here=root/model;here.mkdir()
    raw=here/'raw';raw.mkdir();stage=here/'declared';stage.mkdir()
    report=dict(model=model,deepseek='NOT_RUN',solver='NOT_RUN')
    try:
        report['sources']=fetch(raw,model,cache)
    except Exception as e:
        report['fetch_error']=f'{type(e).__name__}: {e}';return report
    if model=='wrf':
        # These are separate deliveries: native model output versus external
        # boundary forcing. Never treat NOAA SST as an NCAR solver result.
        with xr.open_dataset(raw/'wrf_ci.nc',decode_times=False) as native:
            v=native.T2.load()
            report['ncar_native_T2_read']=dict(title=native.attrs['TITLE'],dimensions=dict(v.sizes),
                units=v.attrs.get('units'),finite_cells=int(np.isfinite(v).sum()),
                minimum_K=float(v.min()),maximum_K=float(v.max()))
    for key,inputpath,declared in [('raw_default',raw/'wrf_ci.nc' if model=='wrf' else raw,False),('declared_component',stage,True)]:
        row=report[key]={};start=monotonic()
        try:
            if declared: inputpath=component_case(model,raw,stage)
            shallow,_=scan_index(str(inputpath),model=model)
            summary,_=discovery.discover(shallow,model,task_goal='evaluate_gain')
            row['desktop_initial_members']=len(shallow.get('file_cards',[]))
            # The backend is also used when the desktop proceeds without DS.
            scan,_=Scanner().scan(str(inputpath));probe=native_dispatch.inspect(scan,model)
            row.update(full_scan_members=len(scan['rows']),native_probe=probe['status'],native_control_count=len(probe['controls']))
            res=service.run_original_workbench(scan,model,here/(key+'_processing'),declared_only=declared)
            man=res['manifest']; row.update(status=man.get('status'),searches=len(res['grid_searches'])+len(res['other_searches']))
            row['quality_checks']={k:v.get('status') for k,v in man.get('final_check',{}).items() if isinstance(v,dict) and 'status' in v}
            path=here/(key+'_download.zip');service.export_original_zip(res,path,None)
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None
                row['download']={'bytes':path.stat().st_size,'sha256':digest(path),'members':z.namelist()}
                if declared: row['independent_readback']=values(model,raw,stage,z)
        except Exception as e:
            row['error']=f'{type(e).__name__}: {e}'
        row['seconds']=round(monotonic()-start,2)
        if qt and declared and 'independent_readback' in row:
            try: report['qt_conversion']=qt_conversion(model,inputpath,raw,stage,here)
            except Exception as e: report['qt_conversion']=dict(error=f'{type(e).__name__}: {e}')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir',type=Path);p.add_argument('--cache',type=Path)
    p.add_argument('--qt',action='store_true',help='also click shipped desktop conversion widgets, replacing only save-file picker')
    p.add_argument('--models',nargs='+',choices=list(SOURCES),default=list(SOURCES))
    args=p.parse_args()
    args.workdir.mkdir(exist_ok=False,parents=True)
    reports=[]
    for m in args.models:
        reports.append(model_run(m,args.workdir,args.cache,args.qt))
        (args.workdir/'receipt.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2,default=str))
        last=reports[-1]
        print(m,[(k,{n:(v[:220] if n=='error' else v) for n,v in x.items() if n in ('status','error','independent_readback')}) for k,x in last.items() if isinstance(x,dict)],last.get('fetch_error',''),flush=True)
    sys.exit(any('independent_readback' not in x.get('declared_component',{}) or (args.qt and 'independent_readback' not in x.get('qt_conversion',{})) for x in reports))
