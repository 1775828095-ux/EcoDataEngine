"""Independent earlier native fitting and real conservative / sample / centre mapping targets."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import (
    area_pair, graph, independent_areas, netcdf, run, AREAL, RATIO, AFFINE,
)

CONSERVATIVE="spatial.regrid.conservative"
MEDIAN="spatial.xarray_median"
BILINEAR="spatial.bilinear"
NEAREST="spatial.regrid.nearest"


def fit_for(a,h,ref,alg):
    assert h.attrs["source_id"]==a.attrs["source_id"]!=ref.attrs["source_id"]
    assert h.attrs["ecodata_resource_role"]=="historical_simulation"
    assert ref.attrs["ecodata_resource_role"]=="training_reference"
    assert ref.attrs["source_role"]=="measured" and h.attrs["source_role"]=="forecast"
    assert len(h.time)==len(ref.time)==730 and len(a.time)==42
    assert h.time_bounds.values[-1,1]<a.time.values[0]
    np.testing.assert_array_equal(h.time_bounds,ref.time_bounds)
    for dim in ("lat","lon"):
        np.testing.assert_array_equal(h[dim],ref[dim])
        np.testing.assert_array_equal(h[dim],a[dim])
        np.testing.assert_array_equal(h[dim+"_bnds"],ref[dim+"_bnds"])
        np.testing.assert_array_equal(h[dim+"_bnds"],a[dim+"_bnds"])
    if alg==AFFINE:
        k,b=np.polyfit(h[AREAL].values.ravel(),ref[AREAL].values.ravel(),1)
        fields=dict(affine_slope=xr.DataArray(k),affine_intercept=xr.DataArray(b))
    else:
        k,b=float(ref[AREAL].sum()/h[AREAL].sum()),0.
        fields=dict(mean_ratio=xr.DataArray(k))
    assert k>0
    return xr.Dataset(fields,attrs=dict(calibration_source_id=a.attrs["source_id"],training_end=str(h.time.values[-1]),
                                       unit=a[AREAL].attrs["units"])),float(k),float(b)


def physical_ctx(a,state,target):
    return AlgorithmContext((EcoDataBundle(a),),AREAL,"continuous",target_lat=tuple(target.lat.values),
                            target_lon=tuple(target.lon.values),parameters=dict(target_grid=target,fitted_state=state))


def route(A,B,only=False):
    up=("fit",A,["source:0"],{})
    return graph(up,*(() if only else (("transform",B,["fit"],{}),)))


def backend_report(result,algorithm):
    item=next(step for step in result.report["trace"] if step["operation"]==algorithm)
    return next(port["metadata"]["report"] for port in item["outputs"].values() if "report" in port["metadata"])


def test_031_real_prior_affine_cells_then_modern_conservative_checked_area():
    a,h,ref,geo=area_pair()
    state,slope,intercept=fit_for(a,h,ref,AFFINE)
    ctx=physical_ctx(a,state,geo)
    g=route(AFFINE,CONSERVATIVE)
    result=run(ctx,g)
    out=result.data.dataset
    raw=a[AREAL].values*slope+intercept
    prior=run(ctx,route(AFFINE,CONSERVATIVE,only=True)).data.dataset
    np.testing.assert_allclose(prior[AREAL],raw,rtol=0,atol=1e-10)
    oracle=independent_areas(raw,a.lat_bnds)
    np.testing.assert_allclose(out[AREAL],oracle,rtol=0,atol=1e-10)
    assert out[AREAL].attrs["spatial_semantics"]=="cell_mean"
    assert out.attrs["calibration_signature"]=="prior_series_affine"
    assert backend_report(result,CONSERVATIVE)["verified_calibrated_area_footprint"]
    for dim in ("lat","lon"):
        np.testing.assert_array_equal(out[dim],geo[dim])
        assert out[dim].attrs["bounds"]==dim+"_bnds"
        np.testing.assert_array_equal(out[dim+"_bnds"],geo[dim+"_bnds"])
    alt=a.copy(deep=True);alt[AREAL].values[7,1,1]+=.9
    edited=run(replace(ctx,sources=(EcoDataBundle(alt),)),g).data.dataset
    delta=(edited[AREAL]-out[AREAL]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[7,0,0]]
    lat_weight=np.diff(np.sin(np.deg2rad(a.lat_bnds.values)),axis=1).ravel()
    assert delta[7,0,0]==pytest.approx(.9*slope*lat_weight[1]/(2*sum(lat_weight[:2])))
    netcdf(out,AREAL)
    payload,_=artifact(out,"specific-affine-and-conservative-real-spatial-bounds.nc",AREAL)
    with xr.open_dataset(BytesIO(payload[1])) as imported:
        np.testing.assert_array_equal(imported[imported.lat.attrs["bounds"]],geo.lat_bnds)
        np.testing.assert_array_equal(imported[imported.lon.attrs["bounds"]],geo.lon_bnds)
        np.testing.assert_array_equal(imported.time_bounds,a.time_bounds)


@pytest.mark.parametrize("bad,reason",[
    ("unmatched_bounds","spatial bounds|footprint"),("missing_bounds","explicit"),
    ("wrong_crs","same geographic CRS"),("outside","outside|footprint"),("unknown_geometry","explicit"),
])
def test_031_no_real_bound_affine_conservative_never_uses_wrong_area(bad,reason):
    a,h,ref,geo=area_pair()
    state,_,_=fit_for(a,h,ref,AFFINE)
    if bad=="unmatched_bounds":
        # Even with identical declared centers, shifted real bounds differ.
        geo.lat_bnds.values[:]+=.026
    if bad=="missing_bounds":a=a.drop_vars("lat_bnds")
    if bad=="wrong_crs":geo=geo.assign_attrs(crs="EPSG:3857")
    if bad=="outside":
        geo=geo.assign_coords(lat=geo.lat+.5)
        geo.lat.attrs["bounds"]="lat_bnds"
        geo.lat_bnds.values[:]+=.5
    ctx=physical_ctx(a,state,geo)
    if bad=="unknown_geometry":ctx=replace(ctx,parameters=dict(fitted_state=state))
    with pytest.raises(ValueError,match=reason):
        run(ctx,route(AFFINE,CONSERVATIVE))


@pytest.mark.parametrize("support",["grid_estimate","cell_mean"])
def test_062_real_affine_target_median_is_of_native_samples_not_an_area_median(support):
    a,h,ref,geo=area_pair()
    for d in (a,h,ref):
        d[AREAL].attrs["spatial_semantics"]=support
    state,slope,intercept=fit_for(a,h,ref,AFFINE)
    g=route(AFFINE,MEDIAN);ctx=physical_ctx(a,state,geo)
    out=run(ctx,g).data.dataset
    physical=a[AREAL]*slope+intercept
    expected=physical.coarsen(lat=2,lon=2,boundary="exact").median().values
    np.testing.assert_allclose(out[AREAL].values,expected,rtol=0,atol=1e-10)
    assert out[AREAL].attrs["spatial_semantics"]=="grid_estimate"
    assert out[AREAL].attrs["source_spatial_semantics"]==support
    assert out[AREAL].attrs["spatial_statistic"]=="sample_median"
    assert "not" in out[AREAL].attrs["spatial_support_basis"]
    assert out.attrs["calibration_signature"]=="prior_series_affine" and out[AREAL].shape==(42,2,2)
    block=a[AREAL].values[8,:2,:2]
    y,x=np.unravel_index(np.argsort(block.ravel())[1],(2,2))
    modified=a.copy(deep=True);modified[AREAL].values[8,y,x]+=.025
    moved=run(replace(ctx,sources=(EcoDataBundle(modified),)),g).data.dataset
    delta=(moved[AREAL]-out[AREAL]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[8,0,0]]
    assert delta[8,0,0]==pytest.approx(.025*slope/2)
    np.testing.assert_array_equal(out.time_bounds,a.time_bounds)
    netcdf(out,AREAL)


@pytest.mark.parametrize("index,alg,kernel",[(74,BILINEAR,"linear"),(76,NEAREST,"nearest")])
def test_074_076_true_prior_ratio_centres_then_actual_exact_spatial_operators(index,alg,kernel):
    a,h,ref,_=area_pair()
    for x in (a,h,ref):
        x[AREAL].attrs["spatial_semantics"]="grid_estimate"
    state,k,b=fit_for(a,h,ref,RATIO)
    geo=xr.Dataset(coords=dict(lat=[24.85,25.38,26.14],lon=[-108.13,-107.61,-106.81]),attrs=dict(crs="EPSG:4326"))
    ctx=physical_ctx(a,state,geo)
    g=route(RATIO,alg)
    results=run(ctx,g)
    out=results.data.dataset
    expected=(a[AREAL]*k).interp(lat=geo.lat,lon=geo.lon,method=kernel)
    np.testing.assert_allclose(out[AREAL],expected,rtol=0,atol=1e-10)
    assert out[AREAL].attrs["spatial_semantics"]=="grid_estimate"
    assert out.attrs["calibration_signature"]=="prior_series_ratio"
    assert [step["algorithm"] for step in results.report["graph"]["nodes"]]==[RATIO,alg]
    alt=a.copy(deep=True);alt[AREAL].values[8,1,1]+=.6
    changed=run(replace(ctx,sources=(EcoDataBundle(alt),)),g).data.dataset
    d=(changed[AREAL]-out[AREAL]).values
    goal=((alt[AREAL]-a[AREAL])*k).interp(lat=geo.lat,lon=geo.lon,method=kernel)
    np.testing.assert_allclose(d,goal.values,rtol=0,atol=1e-10)
    assert np.flatnonzero(np.max(abs(d),axis=(1,2))>1e-10).tolist()==[8]
    if index==76:
        assert np.argwhere(abs(d)>1e-10).tolist()==[[8,1,1]]
        assert d[8,1,1]==pytest.approx(.6*k)
    else:
        assert np.count_nonzero(abs(d)>1e-10)>1
        assert 0.<d[8,1,1]<.6*k
    np.testing.assert_array_equal(out.time_bounds,a.time_bounds)
    netcdf(out,AREAL)


@pytest.mark.parametrize("A,B",[(AFFINE,CONSERVATIVE),(AFFINE,MEDIAN),(RATIO,BILINEAR),(RATIO,NEAREST)])
def test_precomputed_independent_states_found_automatically_in_desktop_catalogue(A,B,tmp_path):
    from ecodata.desktop import field_workflows
    from test_batch021_history_output_directions import desktop_case

    application,history,obs,geometry=area_pair()
    for ds in (application,history,obs):
        ds.attrs["entity_id"]="verified-native-source-grid-fixture"
        if B != CONSERVATIVE:
            ds[AREAL].attrs["spatial_semantics"]="grid_estimate"
    if B in {BILINEAR,NEAREST}:
        geometry=xr.Dataset(coords=dict(lat=[24.85,25.38,26.14],lon=[-108.13,-107.61,-106.81]),
                            attrs=dict(crs="EPSG:4326"))
    fitted,k,intercept=fit_for(application,history,obs,A)
    fitted.attrs.update(ecodata_resource_role="state",ecodata_resource_for=application.attrs["source_id"],
                        ecodata_resource_variable=AREAL,retained_entity_id=application.attrs["entity_id"],split="train")
    catalogue=tmp_path/"checked-prior-fitted-state"
    catalogue.mkdir()
    fitted.to_netcdf(catalogue/"fit.nc")
    work=tmp_path/"algorithm-trial"
    work.mkdir()
    geometry["mesh"]=(("lat","lon"),np.ones(tuple(geometry.sizes[n] for n in ("lat","lon"))),dict(units="1"))
    workflow=graph(("fit",A,["application"],{}),("transform",B,["fit"],{}))
    scan,row=desktop_case(work,[("application",application,AREAL),("geometry",geometry,"mesh")],
                         workflow,AREAL,catalog=catalogue,target="geometry")
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    result=field_workflows.selected_result(scan,row)
    report=result["original_report"][0]
    assert report["output_read_back"] and report["quality"]=="QUALITY_ACCEPTED"
    want=application[AREAL]*k+intercept
    if B==CONSERVATIVE:
        expected=independent_areas(want.values,application.lat_bnds)
    elif B==MEDIAN:
        expected=want.coarsen(lat=2,lon=2,boundary="exact").median().values
    else:
        expected=want.interp(lat=geometry.lat,lon=geometry.lon,method="linear" if B==BILINEAR else "nearest").values
    with xr.open_dataset(BytesIO(result["files"][0][1])) as raw:
        np.testing.assert_allclose(raw[AREAL].values,expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(raw.time_bounds,application.time_bounds)
        if B==CONSERVATIVE:
            np.testing.assert_array_equal(raw.lat_bnds,geometry.lat_bnds)
        if B==MEDIAN:
            assert raw[AREAL].attrs["spatial_statistic"]=="sample_median"
