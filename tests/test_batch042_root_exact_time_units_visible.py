"""Official B42 controlled, complete physical inputs."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx,VAR
from test_batch035_two_source_verified_visible_time import fixture,execute
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds,disk_clock

def with_source(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))

def log(**kw):
    print(json.dumps(kw),flush=True)

def actual_hourly():
    d=genuine_spatial_bounds(physical_grid("2025-04-07T00",96))
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    d[VAR].attrs.update(temporal_semantics="interval_mean",physical_definition="native modeled air-temperature UTC hourly means at fixed native centres")
    return d

@pytest.mark.parametrize("i", (80,92))
def test_actual_units_and_exact_time_in_each_direction(i):
    raw=actual_hourly()
    w=[24,30,61]
    labels=raw.time.values[w]
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,labels))},
              model_constraints={"unit":"K","output_unit":"degC"})
    a,b=([("temporal.raster_nearest",{}),("units.harmonize",{"target_unit":"degC"})] if i==80 else
         [("units.harmonize",{"target_unit":"degC"}),("temporal.raster_nearest",{})])
    path=graph(("A",a[0],["source:0"],a[1]),("B",b[0],["A"],b[1]))
    y=run(c,path).data.dataset
    assert y[VAR].attrs["units"]=="degC"
    np.testing.assert_allclose(y[VAR],raw[VAR].values[w]-273.15,atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(y.time_bounds,raw.time_bounds.values[w])
    n=raw.copy(deep=True);n[VAR].values[w[1],2,2]+=1.17;n[VAR].values[72]+=40.
    m=run(with_source(c,n),path).data.dataset
    d=(m[VAR]-y[VAR]).values
    assert np.argwhere(abs(d)>1.e-9).tolist()==[[1,2,2]] and d[1,2,2]==pytest.approx(1.17)
    with pytest.raises(ValueError):
        run(replace(c,parameters={"raster_target_times":list(map(str,labels+np.timedelta64(1,"m")))}),path)
    assert disk_clock(y)==(True,True)
    netcdf(y,VAR)
    log(case=i,no_interval_shift_and_real_offset=True,three_original_one_hour_intervals=True,upstream_only_B_degC=1.17,netcdf=True)


def test_096_actual_semantic_alias_true_day_then_exact_subset():
    raw=actual_hourly()
    c=ctx(raw)
    a=("A","temporal.semantic",["source:0"],{"target_time_frequency":"1D"})
    b=("B","temporal.raster_nearest",["A"],{})
    days=run(c,graph(a)).data.dataset
    p=replace(c,parameters={"raster_target_times":list(map(str,days.time.values[[1,3]]))})
    y=run(p,graph(a,b)).data.dataset
    np.testing.assert_allclose(y[VAR],raw[VAR].values.reshape((4,24,*raw[VAR].shape[1:])).mean(axis=1)[[1,3]],atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(y.time_bounds,days.time_bounds.values[[1,3]])
    for aaxis in ("lat","lon"):
        np.testing.assert_array_equal(y[aaxis+"_bounds"],raw[aaxis+"_bounds"])
    n=raw.copy(deep=True);n[VAR].values[24+6,2,3]+=3.6;n[VAR].values[6]+=40.
    m=run(with_source(p,n),graph(a,b)).data.dataset
    delta=(m[VAR]-y[VAR]).values
    assert np.argwhere(abs(delta)>1.e-9).tolist()==[[0,2,3]] and delta[0,2,3]==pytest.approx(.15)
    with pytest.raises(ValueError):
        run(replace(p,parameters={"raster_target_times":[str(days.time.values[1]+np.timedelta64(1,"m"))]}),graph(a,b))
    assert disk_clock(y)==(True,True)
    netcdf(y,VAR)
    log(case=96,selected_original_24h_intervals=2,upstream_only_B_K=.15,original_grid_boundaries=True,netcdf=True)


def test_008_native_actual_linear_gap_then_two_matching_visible_clocks():
    c,g,_=fixture(True)
    g["nodes"][0]["algorithm"]="baseline.temporal_linear"
    y=execute(c,g).data.dataset
    fine,coarse=c.sources
    added=fine.dataset.copy(deep=True);added[VAR].values[1,2,2]+=2.4
    changed=execute(replace(c,sources=(EcoDataBundle(added),coarse)),g).data.dataset
    np.testing.assert_allclose((changed[VAR]-y[VAR]).values[:,2,2],[1.26,.42,0.,0.],atol=1.e-9,rtol=0)
    peer=coarse.dataset.copy(deep=True);peer[VAR].values[2]+=1.32
    paired=execute(replace(c,sources=(fine,EcoDataBundle(peer))),g).data.dataset
    assert float(abs(paired[VAR]-y[VAR]).max())>0.1
    wrong=coarse.dataset.assign_coords(time=coarse.dataset.time.values+np.timedelta64(2,"D"))
    wrong.time.attrs.update(coarse.dataset.time.attrs)
    with pytest.raises(ValueError):
        execute(replace(c,sources=(fine,EcoDataBundle(wrong))),g)
    assert y["visible_linear_original_recovered_cells"].sum().item()==1
    assert y["visible_linear_recovered_anchor_contribution"].sum().item()==2
    assert "recovery_mask" not in y[VAR].attrs
    netcdf(y,VAR)
    log(case=8,model_A_actual_donor_B_K=[1.26,.42,0.,0.],peer_changes_independently=True,wrong_clock=False,netcdf=True)


def test_017_visible_two_native_clocks_then_true_new_registered_cubic_geometry():
    cc,_,t=fixture(False)
    f,coarse=cc.sources
    original=f.dataset.time.values[[0,2,3]]
    wanted=t[[1,3,5]]
    lat=np.asarray(f.dataset.lat.values[1:-1])+.038
    lon=np.asarray(f.dataset.lon.values[1:-1])-.027
    geometry=xr.Dataset(coords={"lat":lat,"lon":lon},attrs={"crs":"EPSG:4326"})
    c=replace(cc,parameters={"raster_target_times":list(map(str,wanted)),
                "raster_cubic_target_grid":geometry})
    prefix=("native","bridge.select_time",["source:0"],{"timestamps":list(map(str,original))})
    a=("A","fusion.visible_anchor_residual",["native","source:1"],dict(fine_index=0,residual_strength=.7))
    align=("exact_one","bridge.select_time",["A"],{"timestamps":[str(wanted[1])]})
    b=("B","raster_task.spatial.xarray_cubic",["exact_one"],{})
    before=run(c,graph(prefix,a,align)).data.dataset
    actual=run(c,graph(prefix,a,align,b)).data.dataset
    exact=before[VAR].squeeze("time").interp(lat=lat,lon=lon,method="cubic")
    np.testing.assert_allclose(actual[VAR].values,exact.values,atol=1.e-8,rtol=0)
    np.testing.assert_array_equal(actual.lat,lat)
    np.testing.assert_array_equal(actual.lon,lon)
    np.testing.assert_array_equal(np.asarray(actual.time).reshape(-1),wanted[1:2])
    change=f.dataset.copy(deep=True)
    change[VAR].values[2,1:-1,1:-1]+=1.37
    changed=run(with_source(c,change),graph(prefix,a,align,b)).data.dataset
    u=float(abs(changed[VAR]-actual[VAR]).max())
    assert u>.1
    separate=coarse.dataset.copy(deep=True);separate[VAR].values+=0.61
    change_coarse=run(replace(c,sources=(f,EcoDataBundle(separate))),graph(prefix,a,align,b)).data.dataset
    np.testing.assert_allclose(change_coarse[VAR]-actual[VAR],.183,atol=1.e-8,rtol=0)
    wrong=coarse.dataset.assign_coords(time=coarse.dataset.time.values+np.timedelta64(2,"D"))
    wrong.time.attrs.update(coarse.dataset.time.attrs)
    with pytest.raises(ValueError):
        run(replace(c,sources=(f,EcoDataBundle(wrong))),graph(prefix,a,align,b))
    netcdf(actual,VAR)
    log(case=17,actual_distinct_verified_cubic_centers=True,A_fine_donor_only_B_K=u,A_coarse_peer_only_B_K=.183,netcdf=True)
