"""Exact native scope witnesses. Do not run before B35 verified close/B36 freeze."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter
from ecodata.core.schemas import EcoDataBundle
from ecodata.engines.units import UnitEngine
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch035_median_gp_quality_time import known_day,physical_grid,ctx,VAR
from test_workflow_quality_observation_evidence import example


def test_011_qa_actual_weighted_source_spread_and_values_convert_without_false_total():
    c=example()
    v='pm25'
    rows=c.observations.loc[c.observations.split!='test'].copy()
    rows['station_id']=[f'distinct-quality-measurement-{i}' for i in range(len(rows))]
    rows['variable']='pm25_mass_concentration'
    rows.attrs.update(source_id='actual-unique-verification-cohort',source_role='measured',
                      quality_validation_scope='development_only',temporal_semantics='instantaneous')
    sources=[]
    for i,b in enumerate(c.sources):
        d=b.dataset.copy(deep=True).assign_attrs(source_id=f'actual-two-unique-models-{i}')
        d[v].attrs.update(physical_variable='pm25_mass_concentration',spatial_semantics='grid_estimate',
            temporal_semantics='instantaneous',time_basis='UTC')
        sources.append(EcoDataBundle(d))
    orig=sources[0].dataset[v].attrs['units']
    c=replace(c,sources=tuple(sources),observations=rows,model_constraints={'unit':orig,'output_unit':'mg m-3'},
              parameters={**c.parameters,'require_verified_quality_observations':True})
    a=('quality','fusion.quality_aware',['source:0','source:1'],{})
    b=('unit','units.harmonize',['quality'],{'target_unit':'mg m-3'})
    main=run(replace(c,model_constraints={'unit':orig}),graph(a)).data.dataset
    result=run(c,graph(a,b)).data.dataset
    scale,offset=UnitEngine().affine(orig,'mg m-3')
    assert scale==pytest.approx(.001) and offset==0
    np.testing.assert_allclose(result[v],main[v]*scale,rtol=2e-7,atol=1e-11)
    np.testing.assert_allclose(result.fusion_uncertainty,main.fusion_uncertainty*scale,rtol=2e-7,atol=1e-11)
    assert UnitEngine().equivalent(result.fusion_uncertainty.attrs['units'],'mg m-3')
    assert 'spread' in result.fusion_uncertainty.attrs.get('uncertainty_scope','')
    assert result[v].attrs['units']==result.fusion_uncertainty.attrs['units']
    bumped=sources[0].dataset.copy(deep=True);bumped[v].values[-1,-1]+=1.4
    revised=run(replace(c,sources=(EcoDataBundle(bumped),sources[1])),graph(a,b)).data.dataset
    da=float(abs(revised[v]-result[v]).max());assert da>.0001
    actual=rows.copy(deep=True);actual.loc[rows.index[0],'value']+=.48
    independent=run(replace(c,observations=actual),graph(a,b)).data.dataset
    dg=float(abs(independent[v]-result[v]).max());assert dg>.00003
    netcdf(result,v)
    print(json.dumps(dict(case=11, verified_A_only_delta_mg_m3=da, separate_measured_delta_mg_m3=dg,
                         live_QA_spread_converted_not_total_error=True, actual_aggregation_time=str(result.time.values), netcdf=True)))


def test_022_actual_linear_daily_grid_gap_then_native_plane_med_preserves_original_mask():
    d=known_day('2025-02-01',5)
    d[VAR].attrs.update(spatial_semantics='cell_mean')
    y,x=np.indices(d[VAR].shape[1:]); d[VAR].values[:]=282+.23*y+.48*x+.07*x*y+np.arange(5)[:,None,None]*.04
    d[VAR].values[2,3,3]=np.nan
    a=('native-hole','reconstruction.grid_gap_linear',['source:0'],
           {'grid_gap_recovery':True,'grid_gap_interior_only':True})
    b=('median','spatial.median_filter',['native-hole'],{})
    c=ctx(d)
    full=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[VAR].values,median_filter(full[VAR].values,size=(1,3,3),mode='reflect'),atol=1e-10,rtol=0)
    assert out[VAR].attrs['spatial_semantics']=='grid_estimate'
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(out.grid_gap_recovered,full.grid_gap_recovered)
    assert out[VAR].attrs['before_spatial_median_recovery_mask']=='grid_gap_recovered'
    changed=d.copy(deep=True)
    for j,k in [(2,3),(3,2),(4,3),(3,4)]:
        changed[VAR].values[2,j,k]+=.91
    other=run(replace(c,sources=(EcoDataBundle(changed),)),graph(a,b)).data.dataset
    delta=float(abs(other[VAR]-out[VAR]).max())
    assert delta>.1
    assert np.count_nonzero((other[VAR]-out[VAR]).values[[0,1,3,4]])==0
    netcdf(out,VAR)
    print(json.dumps(dict(case=22, live_recovered_cell_then_logical_actual_median=True, raw_adjusted_neighbor_B_K=delta,netcdf=True)))


def test_086_actual_instant_semantic_then_distinct_bracketed_raster_times():
    d=physical_grid('2025-07-01T01:00',9,instantaneous=True)
    d=d.assign_coords(time=pd_times(d,35))
    d.time.attrs.update(timezone='UTC',time_basis='UTC')
    a=('infill','temporal.semantic',['source:0'],{'target_time_frequency':'10min','temporal_interpolation':'linear'})
    b=('raster','temporal.raster_linear',['infill'],{})
    c=ctx(d)
    key=run(c,graph(a)).data.dataset
    t=key.time.values[[7,14,20]]+np.timedelta64(4,'m')
    c=replace(c,parameters={'raster_target_times':[str(x) for x in t]})
    actual=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(actual[VAR],key[VAR].interp(time=t),atol=1e-10,rtol=0)
    assert actual[VAR].attrs['temporal_semantics']=='instantaneous' and 'time_bounds' not in actual
    changed=d.copy(deep=True);changed[VAR].values[2,2,3]+=.8
    new=run(replace(c,sources=(EcoDataBundle(changed),)),graph(a,b)).data.dataset
    shift=float(abs(new[VAR]-actual[VAR]).max());assert shift>.1
    with pytest.raises(ValueError,match='bracket|outside|window'):
        run(replace(c,parameters={'raster_target_times':[str(key.time.values[0]-np.timedelta64(14,'m'))]}),graph(a,b))
    netcdf(actual,VAR)
    print(json.dumps(dict(case=86, real_original_A_interpolated_times=len(key.time), actual_B_new_UTC=len(t), A_only_moves_actual_B_K=shift,netcdf=True)))


def pd_times(d, minutes):
    return d.time.values[0]+np.arange(d.sizes['time'])*np.timedelta64(minutes,'m')
