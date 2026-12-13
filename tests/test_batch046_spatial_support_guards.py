"""B46: keep physically measured area, estimated centres and complete exact scopes distinct."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds as bounded
from test_gp_residual import case as gp_case
from test_raster_pchip_scoped_interval import VAR, ctx as hour_context, hour


def calc(c,*nodes):
    return run(c,graph(*nodes)).data.dataset


def change(c,d):
    return replace(c,sources=(EcoDataBundle(d),))


def wide(a):
    quarter=(a[1]-a[0])/4
    return tuple(np.column_stack((a-quarter,a+quarter)).ravel())


def test_064_reopened_actual_native_gp_centres_cannot_become_real_area_means():
    c=gp_case();d=c.sources[0].dataset.copy(deep=True);v=c.variable
    d.attrs.update(source_id="model-supply-1",source_role="model_estimate",time_basis="UTC")
    d.time.attrs["timezone"]="UTC"
    d[v].attrs.update(spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
    i,j=np.indices(d[v].shape);d[v].values[:]=9.2+.21*i+.31*j
    obs=c.observations.copy(deep=True)
    obs["station_id"]=[f"real-sensor-A-{i}" for i in range(len(obs))]
    obs.attrs.update(source_id="independent-A-fit",source_role="measured",crs="EPSG:4326",
                     time_basis="UTC",temporal_semantics="instantaneous")
    c=replace(change(c,d),observations=obs)
    a=("A","fusion.gp_residual",["source:0"],{})
    f=calc(c,a)
    assert f[v].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    changed=obs.copy(deep=True);changed.loc[0,"value"]+=.63
    delta=float(abs(calc(replace(c,observations=changed),a)[v]-f[v]).max())
    assert delta>.3
    truth=bounded(d.copy(deep=True))
    truth.attrs["source_id"]="independent-actually-area-field"
    truth[v].attrs["spatial_semantics"]="cell_mean"
    truth[v].values[:]=9.7+.19*i+.14*j
    y,x=wide(truth.lat.values),wide(truth.lon.values)
    sites=pd.DataFrame(dict(latitude=np.asarray(y)[[0,0,4,8]],longitude=np.asarray(x)[[0,3,6,8]],
        station_id=[f"separate-B-sensor-{i}" for i in range(4)],value=[10.1,10.4,10.55,11.2],
        time=pd.Timestamp(truth.time.values),unit=truth[v].attrs["units"],variable=truth[v].attrs["physical_variable"],
        split="train",qc_flag="VALID",source_role="measured"))
    sites.attrs.update(source_id="independent-B-site-file",source_role="measured",time_basis="UTC",
                       crs="EPSG:4326",temporal_semantics="instantaneous")
    cq=replace(change(c,truth),observations=sites,target_lat=y,target_lon=x,
        model_constraints={"unit":truth[v].attrs["units"]},parameters=dict(beta=0.,adaptive=False,
          adaptive_smoothing=False,trusted_peak_constraints=False))
    b=("B","downscale.qp",["source:0"],{})
    native=calc(cq,b)
    np.testing.assert_allclose(native[v].values.reshape(5,2,5,2).mean((1,3)),truth[v],atol=1e-7)
    with pytest.raises(ValueError,match="QP needs actual areal coarse"):
        calc(change(cq,f),b)
    ff,_=artifact(f,"gp-centres.nc",v)
    with xr.open_dataset(BytesIO(ff[1])) as q:
        assert q[v].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        with pytest.raises(ValueError,match="QP needs actual areal coarse"):
            calc(change(cq,q.load()),b)
    netcdf(native,v)
    print(json.dumps(dict(case=64,guarded=True,actual_A_station_only=delta,independent_actual_area_QP=True,netcdf=True)))


def test_084_reopened_changed_grid_class_samples_cannot_be_relabelled_real_area():
    v="land_cover"
    i,j=np.indices((8,8));category=np.where(i+j<6,1,np.where(i>j,4,8))
    d=bounded(xr.Dataset({v:(("lat","lon"),category,dict(units="1",physical_variable="land_cover_category",
        data_kind="categorical",spatial_semantics="cell_category"))},coords=dict(lat=28.75+.5*np.arange(8),
        lon=111.25+.5*np.arange(8)),attrs=dict(crs="EPSG:4326",source_role="measured",source_id="native-complete-land-cells")))
    y,x=[tuple(d[k].values.reshape(4,2).mean(1)) for k in ("lat","lon")]
    c=AlgorithmContext((EcoDataBundle(d),),v,"categorical",y,x)
    a=("A","spatial.regrid.nearest",["source:0"],{})
    b=("B","spatial.xarray_fractions",["A"],{})
    fit=calc(c,a)
    assert fit[v].attrs["spatial_semantics"]=="category_point_estimate"
    assert fit[v].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    assert fit.attrs["source_role"]=="model_estimate" and fit[v].shape==(4,4)
    with pytest.raises(ValueError,match="confirmed cell-category support"):
        calc(c,a,b)
    with pytest.raises(ValueError,match="Invalid parameter value|confirmed cell-category support"):
        calc(c,a,(*b[:3],{"spatial_semantics":"cell_category"}))
    with pytest.raises(ValueError,match="confirmed cell-category support"):
        calc(replace(c,parameters={"spatial_semantics":"cell_category"}),a,b)
    cf,_=artifact(fit,"nearest-class-centres.nc",v)
    with xr.open_dataset(BytesIO(cf[1])) as q:
        spoil=("B",b[1],["source:0"],{})
        with pytest.raises(ValueError,match="confirmed cell-category support"):
            calc(replace(change(c,q.load()),parameters={"spatial_semantics":"cell_category"}),spoil)
    native=calc(c,("B",b[1],["source:0"],{}))
    np.testing.assert_allclose(native[v].sum("category"),1,atol=1e-9,rtol=0)
    assert bool(((native[v]>0)&(native[v]<1)).any())
    same=calc(replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values)),a)
    assert same[v].attrs["spatial_semantics"]=="cell_category"
    np.testing.assert_array_equal(same[v],d[v])
    netcdf(native,v)
    print(json.dumps(dict(case=84,guarded=True,actual_equal_grid_categories_preserved=True,original_area_control=True,netcdf=True)))


def test_078_actual_ordinary_raster_reconstruction_already_has_every_cell():
    d=hour(1)
    c=replace(hour_context(d),parameters={"grid_gap_recovery":True})
    a=("A","raster_task.station.pykrige_ordinary",["source:0"],{})
    b=("B","reconstruction.grid_gap_nearest",["A"],{})
    f=calc(c,a)
    assert bool(np.isfinite(f[VAR]).all())
    np.testing.assert_array_equal(f.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError) as e:
        calc(c,a,b)
    assert e.value.details["kind"]=="no_new_information" and e.value.trace[-1]["executed"] is False
    with pytest.raises(ValueError,match="Timed"):
        calc(change(c,f),("B",b[1],["source:0"],{}))
    with pytest.raises(ValueError):
        calc(replace(c,parameters={"grid_gap_recovery":False}),a,b)
    netcdf(f,VAR)
    print(json.dumps(dict(case=78,typed_noop=True,B_executed=False,netcdf=True)))
