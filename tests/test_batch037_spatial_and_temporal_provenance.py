"""B37 causal native support witnesses, run only once B36 is fully sealed."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch035_median_gp_quality_time import physical_grid,ctx,VAR
from test_workflow_quality_observation_evidence import example


def test_027_actual_quality_then_median_uses_model_values_but_not_stale_errors():
    base=example()
    v='pm25'
    obs=base.observations.loc[base.observations.split!='test'].copy()
    obs['station_id']=[f'independent-actual-QA-original-{i}' for i in range(len(obs))]
    obs['variable']='pm25'
    obs.attrs.update(source_id='actual-independent-QA-gauges',source_role='measured',
                    temporal_semantics='instantaneous',quality_validation_scope='development_only')
    src=[]
    for i,b in enumerate(base.sources):
        d=b.dataset.copy(deep=True).assign_attrs(source_id=f'actual-independent-model-qa-{i}')
        d[v].attrs.update(physical_variable='pm25',spatial_semantics='grid_estimate',
                         temporal_semantics='instantaneous',time_basis='UTC')
        src.append(EcoDataBundle(d))
    source_ds=src[0].dataset
    geo=xr.Dataset(coords={k:source_ds[k].values.reshape(4,2).mean(axis=1) for k in ("lat","lon")},
                   attrs={"crs":"EPSG:4326"})
    c=replace(base,sources=tuple(src),observations=obs,
              target_lat=tuple(geo.lat.values),target_lon=tuple(geo.lon.values),
              parameters={**base.parameters,"target_grid":geo,'require_verified_quality_observations':True})
    a=('adjust','fusion.quality_aware',['source:0','source:1'],{})
    b=('median','spatial.xarray_median',['adjust'],{})
    p=run(c,graph(a)).data.dataset
    assert 'fusion_uncertainty' in p and p[v].shape==(8,8)
    audited=run(c,graph(a,b))
    result=audited.data.dataset
    expected=p[v].coarsen(lat=2,lon=2,boundary="exact").median()
    np.testing.assert_allclose(result[v],expected,rtol=0,atol=3e-6)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(result[axis],geo[axis])
    assert ('fusion_uncertainty' not in result and result[v].attrs['spatial_semantics']=='grid_estimate'
            and result[v].attrs["spatial_statistic"]=="sample_median")
    assert [row["algorithm"] for row in audited.report["graph"]["nodes"]]==["fusion.quality_aware","spatial.xarray_median"]
    tail=next(row for row in audited.report["trace"] if row["operation"]=="spatial.xarray_median")
    provenance=next(x["metadata"]["report"] for x in tail["outputs"].values() if "report" in x["metadata"])
    assert provenance["verified_qa_centre_sample_median"]
    assert provenance["destination_area_statistic_verified"] is False
    assert provenance["excluded_uncertainty"]==["fusion_uncertainty"]
    d=src[0].dataset.copy(deep=True);d[v].values[1:4,1:4]+=2.1
    c1=replace(c,sources=(EcoDataBundle(d),src[1]))
    shifted_p=run(c1,graph(a)).data.dataset
    altered=run(c1,graph(a,b)).data.dataset
    np.testing.assert_allclose(altered[v],shifted_p[v].coarsen(lat=2,lon=2,boundary="exact").median(),rtol=0,atol=3e-6)
    shift=float(abs(altered[v]-result[v]).max())
    assert shift>.15
    netcdf(result,v)
    print(json.dumps(dict(case=27, actual_A_only_delta_B=shift, QA_conditional_stale_spread_dropped=True,
                          physical_target_bins=16, source_grid_centres=64, netcdf=True)))


def test_036_real_raster_linear_interpolation_then_temperature_offset_at_exact_support():
    d=physical_grid('2025-07-01T07:00',7,instantaneous=True)
    target=d.time.values[[1,3,4]]+np.timedelta64(30,'m')
    c=replace(ctx(d),parameters={'raster_target_times':[str(x) for x in target]},
              model_constraints={'unit':'K','output_unit':'degC'})
    a=('time','temporal.raster_linear',['source:0'],{})
    b=('unit','units.harmonize',['time'],{'target_unit':'degC'})
    out=run(c,graph(a,b)).data.dataset
    expected=d[VAR].interp(time=target)-273.15
    np.testing.assert_allclose(out[VAR],expected,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(out.time,target)
    assert 'time_bounds' not in out and out[VAR].attrs['temporal_semantics']=='instantaneous'
    d1=d.copy(deep=True);d1[VAR].values[1,2,2]+=1.6
    new=run(replace(c,sources=(EcoDataBundle(d1),)),graph(a,b)).data.dataset
    change=(new[VAR]-out[VAR]).values
    assert np.argwhere(abs(change)>1e-10).tolist()==[[0,2,2]] and change[0,2,2]==pytest.approx(.8)
    with pytest.raises(ValueError,match='bracket'):
        run(replace(c,parameters={'raster_target_times':[str(d.time.values[0]-np.timedelta64(15,'m')),str(target[0]),str(target[1])]}),graph(a,b))
    with pytest.raises(ValueError,match='instantaneous|interval'):
        run(replace(c,sources=(EcoDataBundle(physical_grid('2025-07-01T07:00',7)),)),graph(a,b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=36, A_raw_only_movement_B_degree_C=.8, true_UTC_instants=3, netcdf=True)))


def test_046_spatial_only_median_at_each_native_instant_then_true_new_time_linear():
    d=physical_grid('2025-07-01T10',7,instantaneous=True)
    d[VAR].attrs.update(spatial_semantics='grid_estimate')
    target=d.time.values[[1,3,4]]+np.timedelta64(30,'m')
    c=replace(ctx(d),parameters={'raster_target_times':[str(t) for t in target]})
    a=('filter','spatial.median_filter',['source:0'],{})
    b=('time','temporal.raster_linear',['filter'],{})
    m=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(m.time,d.time)
    np.testing.assert_allclose(m[VAR],median_filter(d[VAR].values,size=(1,3,3),mode='reflect'),rtol=0,atol=1e-10)
    np.testing.assert_allclose(out[VAR],m[VAR].interp(time=target),rtol=0,atol=1e-10)
    assert out[VAR].attrs['temporal_semantics']=='instantaneous' and 'time_bounds' not in out
    bumped=d.copy(deep=True);bumped[VAR].values[1,2:5,2:5]+=1.4
    changed=run(replace(c,sources=(EcoDataBundle(bumped),)),graph(a,b)).data.dataset
    delta=(changed[VAR]-out[VAR]).values
    assert float(delta[0,3,3])>.6 and np.all(delta[1:]==0)
    with pytest.raises(ValueError,match='bracket'):
        run(replace(c,parameters={'raster_target_times':[str(target[0]),str(target[1]),str(d.time.values[-1]+np.timedelta64(20,'m'))]}),graph(a,b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=46, spatial_median_only_independent_actual_epochs=7, new_actual_B_times=3,
                          only_A_spatial_donors_changed_B_in_first_actual_instant_K=float(delta[0,3,3]),netcdf=True)))
