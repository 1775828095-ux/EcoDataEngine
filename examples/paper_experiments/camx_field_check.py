"""Exercise the public selector on the existing CAMx fixture. Output is a new directory."""
from pathlib import Path
import argparse, shutil, json
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
from pyproj import CRS, Transformer
import exp6_camx_downstream as cam
from ecodata.algorithms import platform_search as api
from ecodata.evaluation.field_distortions import distort, SCENARIOS


def benchmark(folder, scenarios, seed, strength, native, support):
  folder.mkdir(parents=True,exist_ok=False)
  rows=[]
  cam._ensure_stage_inputs()
  ic=cam.STAGE_DIR/'ic.36km.20160610.nc'
  with Dataset(ic) as original:
   if int(original.GDTYP)!=2:raise ValueError('Verified Lambert grid required')
   available=[s for s in ['O3','PEC','PNO3','PSO4','PNH4','HOA'] if s in original.variables]
   ny,nx=original[available[0]].shape[-2:]
   projection=CRS.from_proj4(f'+proj=lcc +lat_1={original.P_ALP} +lat_2={original.P_BET} +lat_0={original.YCENT} +lon_0={original.P_GAM} +R=6370000 +units=m')
   xx,yy=np.meshgrid(original.XORIG+(np.arange(nx)+.5)*original.XCELL,original.YORIG+(np.arange(ny)+.5)*original.YCELL)
   lon,lat=Transformer.from_crs(projection,'EPSG:4326',always_xy=True).transform(xx,yy)
   if not 3 <= support <= nx*ny-80:
    raise ValueError('Insufficient disjoint spatial support')
   perm=np.random.default_rng(seed).permutation(nx*ny)
   held=perm[:80]
   train=perm[80:80+support]
   for scenario in scenarios:
    case=scenario;paths={}
    for method in ['Raw','Global_ratio','Selected','Delivered']:
     path=folder/(case+'_'+method+'.nc')
     if not path.exists():shutil.copyfile(ic,path)
     paths[method]=path
    for species in available:
     checkpoint=folder/(case+'_'+species+'_selection.json')

     truth=np.asarray(original[species][:],float);base=distort(truth,scenario,strength=strength,seed=seed);surf=truth[0,0];bg=base[0,0]
     reported_unit=str(original[species].units).strip()
     unit='ppm' if species=='O3' else 'ug/m3'
     quantity=species.casefold()
     attrs=dict(units=unit,physical_variable=quantity,physical_definition='Controlled initial concentration',spatial_semantics='grid_estimate',temporal_semantics='instantaneous',data_kind='continuous',
       source_reported_units=reported_unit,unit_basis='CAMx IC concentration port, User Guide 7.30 section 3.4.2.6; numeric values unchanged')
     field=xr.Dataset({species:(('time','point'),bg.reshape(1,-1),attrs)},
        coords=dict(time=pd.to_datetime(['2016-06-10']),point=np.arange(nx*ny),
                    lat=('point',lat.ravel()),lon=('point',lon.ravel())),
        attrs=dict(crs='EPSG:4326',source_id=case+'_'+species))
     obs=pd.DataFrame(dict(time=pd.Timestamp('2016-06-10'),station_id=[f'p{i}' for i in train],longitude=lon.ravel()[train],latitude=lat.ravel()[train],value=surf.ravel()[train],unit=unit,variable=quantity,split='train',crs='EPSG:4326',temporal_semantics='instantaneous'))
     target=xr.Dataset(coords=dict(point=np.arange(nx*ny),lat=('point',lat.ravel()),lon=('point',lon.ravel())),attrs=dict(crs='EPSG:4326'))
     items=[api.SearchInput('background.nc','primary',field.to_netcdf()),api.SearchInput('observations.csv','observations',obs.to_csv(index=False).encode()),api.SearchInput('target.nc','target',target.to_netcdf())]
     req=dict(task='multisource',variable=species,unit=unit,physical_variable=quantity,semantic_type='continuous',temporal_semantics='instantaneous',allow_training=True,processing_goal='spatial_fusion',nonnegative=True,search_stopping=dict(enabled=False))
     run=folder/(case+'_'+species+'_automatic_v2')
     result=api.process_current_input(items,req,run,budget=dict(objective_limit=140,total_call_limit=280,proposal_limit=100,wall_seconds=40),seed=seed)
     selected=result.get('candidate_product') or result['product']
     with xr.open_dataset(selected) as out:surface=np.asarray(out[species]).reshape(ny,nx)
     if not np.isfinite(surface).all() or (surface<0).any():raise ValueError('Incomplete/nonphysical selected concentration output')
     with xr.open_dataset(result['product']) as out:
      delivered=np.asarray(out[species]).reshape(ny,nx)
     if not np.isfinite(delivered).all() or (delivered<0).any():raise ValueError('Invalid delivered IC')
     prior=float(surf.ravel()[train].sum()/bg.ravel()[train].sum()) if bg.ravel()[train].sum()>0 else 1.
     for method,path in paths.items():
      # Surface observations alone cannot justify changing upper layers.
      corrected=base.copy()
      if method=='Global_ratio':
       corrected[0,0]=bg*prior
      elif method=='Selected':
       corrected[0,0]=surface
      elif method=='Delivered' and result['delivery_status']!='BASELINE_RETAINED':
       corrected[0,0]=delivered
      err=(corrected[0,0]-surf).ravel()[held]
      rows.append(dict(scenario=case,method=method,species=species,support=support,seed=seed,strength=strength,
        delivery_status=result['delivery_status'],held_rmse=float(np.mean(err**2)**.5),
        volume_rmse=float(np.mean((corrected-truth)**2)**.5),reported_unit=reported_unit,port_unit=unit))
      with Dataset(path,'r+') as dest:dest[species][:]=corrected
     checkpoint.write_text(json.dumps(result['best']['key']))
    pd.DataFrame(rows).to_csv(folder/'initial_fields.csv',index=False)
    print(case,flush=True)
  if native:
    import uuid
    cam.VM_BASE='/opt/ecodata/field_check_'+uuid.uuid4().hex
    client,proc=cam._connect_vm()
    results=[]
    try:
      cam._sync_base_inputs(client)
      reference=cam._run_camx_case(client,'reference')
      for case in scenarios:
       for method in paths:
        output=cam._run_camx_case(client,case+'_'+method,('ic',folder/(case+'_'+method+'.nc')))
        for key in ['O3','PM25']:
         results.append(dict(case=case,method=method,indicator=key if key=='O3' else 'five_components',
              rmse=float(np.mean((output[key]-reference[key])**2)**.5)))
        pd.DataFrame(results).to_csv(folder/'native.csv',index=False)
    finally:
      client.close()
      if proc is not None:proc.terminate()


if __name__=='__main__':
  parser=argparse.ArgumentParser()
  parser.add_argument('folder',type=Path)
  parser.add_argument('--scenarios',choices=SCENARIOS,nargs='+',default=SCENARIOS)
  parser.add_argument('--seed',type=int,default=11)
  parser.add_argument('--strength',type=float,default=.4)
  parser.add_argument('--support',type=int,default=100)
  parser.add_argument('--native',action='store_true')
  benchmark(**vars(parser.parse_args()))
