"""A verified interior nearest estimate and a distinct calibrated station cohort at one UTC instant."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_raster_pchip_scoped_interval import ctx,VAR

A=('A','reconstruction.grid_gap_nearest',['source:0'],dict(grid_gap_recovery=True,grid_gap_interior_only=True))
B=('B','bias.station_affine',['A'],{})

def case():
    grid=physical_grid('2025-07-03T04',1,instantaneous=True)
    j,i=np.indices(grid[VAR].shape[-2:])
    grid[VAR].values[0]+= .045*j**2+.021*i**2
    grid[VAR].values[0,2,2]=np.nan
    points=[(1,1),(1,3),(3,1),(3,3),(3,4),(4,2),(4,4)]
    obs=pd.DataFrame(dict(station_id=[f'actual-named-sensor-B42-{k}' for k in range(len(points))],
        latitude=[grid.lat.values[y] for y,x in points],longitude=[grid.lon.values[x] for y,x in points],
        value=[273.4+.96*(float(grid[VAR].values[0,y,x])-273.15)+.23*np.sin(k*.56) for k,(y,x) in enumerate(points)],
        time=pd.Timestamp(grid.time.values[0]).tz_localize('UTC'),unit='K',split='train',qc_flag='VALID',
        variable='air_temperature'))
    obs.attrs.update(source_id='distinct-measured-calibration-sensor-B42',source_role='measured',crs='EPSG:4326',
                    temporal_semantics='instantaneous',time_basis='UTC')
    return replace(ctx(grid),parameters=dict(calibration_observations=obs,observation_crs='EPSG:4326')),grid,obs

def test_080_actual_nearest_repair_affine_drives_new_value_and_original_time():
    c,g,obs=case()
    front=run(c,graph(A)).data.dataset
    assert np.isfinite(front[VAR]).all()
    prod=run(c,graph(A,B)).data.dataset
    assert prod.time.ndim==0 and prod.time.values==g.time.values[0] and 'time_bounds' not in prod
    np.testing.assert_array_equal(prod.grid_gap_recovered,np.isnan(g[VAR].values[0]))
    q=g.copy(deep=True);q[VAR].values[0,1:4,1:4]+=.8
    r=run(replace(c,sources=(EcoDataBundle(q),)),graph(A,B)).data.dataset
    d=float((r[VAR]-prod[VAR]).values[2,2]);assert abs(d)>.06
    obs2=obs.copy(deep=True);obs2['value']+=.64
    z=run(replace(c,parameters=dict(c.parameters,calibration_observations=obs2)),graph(A,B)).data.dataset
    np.testing.assert_allclose(z[VAR]-prod[VAR],.64,rtol=0,atol=1.e-8)
    netcdf(prod,VAR)
    detached=replace(c,sources=(EcoDataBundle(front),))
    with pytest.raises(ValueError,match='Finite single 2D background'):
        run(detached,graph(('B',B[1],['source:0'],{})))
    print(json.dumps(dict(case=80,verdict='N',actual_A_same_UTC_repaired_cells=1,
        only_A_neighbours_move_B_at_original_gap_K=d,independent_B_only_station_shift_K=.64,NetCDF=True)))

@pytest.mark.parametrize('fault,reason',[('same','distinct identified measured'),('clock','times differ|same'),('bounds','instantaneous|Finite single 2D background'),('border','Interior-only|continuous background|same-UTC|[Ff]inite|independent'),('unbounded','explicit bounded nearest'),('held','train|holdout')])
def test_080_nearest_station_affine_never_accepts_unknown_earlier_role_clock_or_extrapolation(fault,reason):
    c,d,p=case()
    if fault=='same':p.attrs['source_id']=d.attrs['source_id']
    if fault=='clock':p['time']+=pd.Timedelta('1h')
    if fault=='bounds':
        d['time_bounds']=(('time','edge'),np.column_stack((d.time.values,d.time.values+np.timedelta64(1,'h'))))
        d.time.attrs['bounds']='time_bounds'
    if fault=='border':d[VAR].values[0,0,0]=np.nan
    if fault=='held':p['split']='holdout'
    a=(*A[:3],dict(grid_gap_recovery=True)) if fault=='unbounded' else A
    with pytest.raises(ValueError,match=reason):
        run(replace(c,sources=(EcoDataBundle(d),)),graph(a,B))
