"""Real early station calibration and physical xclim months; conservative cells are not 1D."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import REG, SIM, VAR, fixture, runtime
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture, repaired
from test_batch018_station_nearest_and_monthly_xclim import xclim_monthly
from test_workflow_prior_gap49 import VAR as RAIN, rain
from test_workflow_station_series import dataset

RATIO = "bias.prior_series_ratio"
EXTREME = "bias.xsdba_extreme"
AREA = "spatial.conservative"


def monthly_inputs(unit="mm/day"):
    # Deliberately build the earlier finite modeled trajectory independently
    # of the application, and calculate one prior coefficient using a distinct
    # complete observed trajectory from the same site.
    _,previous,reference,_=dqm_fixture()
    old=previous.assign({VAR:repaired(previous)})
    a=dataset("D",60,daily=True,station=True,earliest="2024-01-01",unit=unit)
    a.attrs["source_role"]="forecast"
    meaning=("interval_mean" if unit=="mm/day" else "interval_total")
    for station in (a,old,reference):
        station.time.encoding["units"]=station.time_bounds.encoding["units"]="days since 2000-01-01"
        station[VAR].attrs.update(units=unit,temporal_semantics=meaning)
    assert old.attrs["source_id"]==a.attrs["source_id"] and reference.attrs["source_id"]!=a.attrs["source_id"]
    assert old.time_bounds.values[-1,1]<=a.time_bounds.values[0,0]
    assert np.array_equal(old.time_bounds.values,reference.time_bounds.values)
    factor=float(reference[VAR].sum()/old[VAR].sum())
    state=xr.Dataset(dict(mean_ratio=xr.DataArray(factor)),attrs=dict(unit=unit,calibration_source_id=SIM,
                                                training_end=str(old.time.values[-1])))
    ctx=replace(daily_scaling_context(a,old,reference),parameters=dict(fitted_state=state))
    first=dict(id="monthly_correction",algorithm=RATIO,parents=["source:0"],parameters={})
    return a,ctx,first,factor


@pytest.mark.parametrize("unit,method,meaning,expected_unit,expected_meaning",[
    ("mm/day","mean","interval_mean","mm/day","interval_mean"),
    ("mm/day","accumulation","rate","mm","interval_total"),
    ("mm","sum","interval_total","mm","interval_total"),
])
def test_079_prior_ratio_retains_real_monthly_mean_or_integrates_to_amount(unit,method,meaning,expected_unit,expected_meaning):
    a,ctx,first,factor=monthly_inputs(unit)
    if method=="accumulation":
        ctx=replace(ctx,model_constraints=dict(output_unit="mm"))
    graph=xclim_monthly(first,method,meaning)
    p=UnifiedAlgorithmPipeline(REG)
    result=p.run_graph(ctx,graph,auto_bridge=False,allow_method_replanning=False)
    out=result.data.dataset
    assert [r["algorithm"] for r in result.report["graph"]["nodes"]]==[RATIO,"temporal.xclim_statistics"]
    assert out.attrs["calibration_signature"]=="prior_series_ratio" and out.attrs["algorithm_backend"]=="xclim"
    reducer="mean" if method=="mean" else "sum"
    goal=getattr((a[VAR]*factor).resample(time="MS"),reducer)().values
    np.testing.assert_allclose(out[VAR],goal,rtol=0,atol=1e-10)
    assert (out[VAR].attrs["units"],out[VAR].attrs["temporal_semantics"])==(expected_unit,expected_meaning)
    assert out.contributing_sample_count.values[:,0,0].tolist()==[31,29]
    bounds=np.array([["2024-01-01","2024-02-01"],["2024-02-01","2024-03-01"]],dtype="datetime64[ns]")
    np.testing.assert_array_equal(out.time_bounds.values,bounds)
    if method=="accumulation":
        assert out[VAR].attrs["source_rate_unit"]=="mm/day"
        assert out[VAR].attrs["source_temporal_semantics"]=="interval_mean"
        # Explicit no-APE variant must still require and verify interval bounds.
        graph["nodes"][-1]["parameters"]["ape_complete_periods"]=False
    perturb=a.copy(deep=True);perturb[VAR].values[6,0,0]+=.8
    moved=p.run_graph(replace(ctx,sources=(EcoDataBundle(perturb),)),graph,auto_bridge=False).data.dataset
    d=(moved[VAR]-out[VAR]).values[:,0,0]
    assert d[0]==pytest.approx(.8*factor/(31 if method=="mean" else 1.)) and d[1]==pytest.approx(0)
    np.testing.assert_array_equal(moved.time_bounds.values,bounds)
    file,_=artifact(out,"actual-monthly-station-ratio-scientific-units.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as r:
        np.testing.assert_allclose(r[VAR],goal,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(r.time_bounds.values,bounds)
        assert r[VAR].attrs["units"]==expected_unit


@pytest.mark.parametrize("method,meaning,problem,reason",[
    ("sum","interval_total","none","actual daily rates"),
    ("accumulation","interval_total","none","actual daily rates"),
    ("accumulation","rate","unit","explicit mm output"),
    ("accumulation","rate","partial","do not cover every requested period"),
    ("accumulation","rate","clock","verified UTC day basis|time_basis"),
    ("accumulation","rate","wrong_meaning","actual daily mm/day means"),
    ("accumulation","rate","bounds","intervals labelled at their start"),
])
def test_079_never_relabels_rate_or_claims_fabricated_month(method,meaning,problem,reason):
    a,ctx,first,factor=monthly_inputs()
    if problem=="partial":a=a.isel(time=slice(1,None))
    if problem=="clock":a.attrs["time_basis"]="local-day"
    if problem=="wrong_meaning":a[VAR].attrs["temporal_semantics"]="instantaneous"
    if problem=="bounds":a.time_bounds.values[:]+=np.timedelta64(1,"h")
    modified=replace(ctx,sources=(EcoDataBundle(a),),model_constraints={} if problem=="unit" else dict(output_unit="mm"))
    g=xclim_monthly(first,method,meaning)
    with pytest.raises((ValueError, ValidationError),match=reason):
        UnifiedAlgorithmPipeline(REG).run_graph(modified,g,auto_bridge=False,allow_method_replanning=False)


def test_011_legacy_conservative_real_area_365_later_730_earlier_never_squeezes_to_extreme():
    fy,fx=([24.75,25.25,25.75,26.25],[-108.25,-107.75,-107.25,-106.75])
    cy,cx=([25.,26.],[-108.,-107.])

    def support(ds,width):
        for dim in ("lat","lon"):
            expected=dim+"_bounds";axis=ds[dim].values
            ds[expected]=((dim,"spatial_bnds"),np.column_stack([axis-width/2,axis+width/2.]))
            ds[dim].attrs["bounds"]=expected
        return ds

    def distributed(start,n,axes,measured=False):
        t=np.arange(n,dtype=float);yy,xx=np.meshgrid(axes[0],axes[1],indexing="ij")
        if measured:
            v=18.+.58*np.sin(t[:,None,None]*.14)+4.6*(np.cos(t[:,None,None]*.33)**8)+.17*yy[None]+.18*xx[None]
        else:
            v=26.+.71*np.sin(t[:,None,None]*.16)+5.3*(np.cos(t[:,None,None]*.23)**8)+.36*yy[None]+.16*xx[None]
        return rain(start,n,axes,v,role="training_reference" if measured else None)
    app=support(distributed("2025-01-01",365,(fy,fx)),.5)
    old=support(distributed("2022-01-01",730,(fy,fx)),.5)
    gauges=support(distributed("2022-01-01",730,(cy,cx),measured=True),1.)
    target=support(xr.Dataset(coords=dict(lat=cy,lon=cx),attrs=dict(crs="EPSG:4326")),1.)
    p=UnifiedAlgorithmPipeline(REG)
    A=dict(id="area",algorithm=AREA,parents=["source:0"],parameters={})
    ctx=AlgorithmContext((EcoDataBundle(app),),RAIN,"continuous",target_lat=tuple(cy),target_lon=tuple(cx),
                         parameters=dict(target_grid=target))

    def regrid(data):
        return p.run_graph(replace(ctx,sources=(EcoDataBundle(data),)),
            dict(nodes=[A],output="area"),auto_bridge=False,allow_method_replanning=False).data.dataset
    later,earlier=regrid(app),regrid(old)
    assert later[RAIN].shape==(365,2,2) and earlier[RAIN].shape==(730,2,2)
    assert later[RAIN].attrs["spatial_semantics"]=="cell_mean"
    assert np.isfinite(later[RAIN]).all() and np.isfinite(earlier[RAIN]).all() and np.isfinite(gauges[RAIN]).all()
    l=np.deg2rad(app.lat_bounds.values[:2]);weight=np.sin(l[:,1])-np.sin(l[:,0])
    expect=(app[RAIN].values[5,:2,:2].mean(axis=1)*weight).sum()/weight.sum()
    assert later[RAIN].values[5,0,0]==pytest.approx(expect,abs=1e-10)
    changed=app.copy(deep=True);changed[RAIN].values[5,1,1]+=.8
    d=(regrid(changed)[RAIN]-later[RAIN]).values
    assert np.count_nonzero(abs(d)>1e-10)==1 and d[5,0,0]==pytest.approx(.8*weight[1]/(2*sum(weight)))
    B=dict(id="tail",algorithm=EXTREME,parents=["area"],parameters={})
    supplied=replace(ctx,parameters={**ctx.parameters,"cluster_thresh":"16 mm/day",
                           "q_thresh":.91,"training_reference":gauges[RAIN].assign_attrs(split="train"),
                           "historical_simulation":earlier[RAIN].assign_attrs(split="train")})
    with pytest.raises(ValueError,match="one-dimensional time series"):
        p.run_graph(supplied,dict(nodes=[A,B],output="tail"),auto_bridge=False,allow_method_replanning=False)
    f,_=artifact(later,"conservative-areal-time-grid-not-a-series.nc",RAIN)
    with xr.open_dataset(BytesIO(f[1])) as file:
        np.testing.assert_allclose(file[RAIN],later[RAIN],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(file.time_bounds.values,later.time_bounds.values)


def test_027_actual_dynamic_correction_and_affine_are_choices_not_repeated_fit():
    a,old,gauge,_=fixture()
    rng=np.random.default_rng(20261212)
    la=rng.uniform(float(a.lat.min())+.01,float(a.lat.max())-.01,42)
    lo=rng.uniform(float(a.lon.min())+.01,float(a.lon.max())-.01,42)
    observations=pd.DataFrame(dict(station_id=[f"same-epoch-site-{i}" for i in range(42)],latitude=la,longitude=lo,
         value=31.0+.68*(la-30.)+.47*(lo-110.)+.07*np.sin(np.arange(42)),unit="mm/day",split="train",qc_flag="VALID"))
    pipe=UnifiedAlgorithmPipeline(REG)
    dyn=dict(id="dynamic",algorithm="bias.dynamic_regime",parents=["source:0"],parameters={})
    ctx=replace(runtime(a,gauge),observations=observations)
    first=pipe.run_graph(ctx,dict(nodes=[dyn],output="dynamic"),auto_bridge=False).data.dataset
    assert first.attrs["bias_adjustment_applied"]=="bias.dynamic_regime" and float(abs(first[VAR]-a[VAR]).max())>.05
    scalar,old,early_truth,_=dqm_fixture()
    scalar=scalar.assign({VAR:repaired(scalar)})
    slope,intercept=np.polyfit(repaired(old).values[:,0,0],early_truth[VAR].values[:,0,0],1)
    state=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
        attrs=dict(calibration_source_id=SIM,training_end=str(old.time.values[-1])))
    ctx2=replace(daily_scaling_context(scalar,old,early_truth),parameters=dict(fitted_state=state))
    affine=dict(id="affine",algorithm="bias.prior_series_affine",parents=["source:0"],parameters={})
    second=pipe.run_graph(ctx2,dict(nodes=[affine],output="affine"),auto_bridge=False).data.dataset
    assert second.attrs["calibration_signature"]=="prior_series_affine"
    np.testing.assert_allclose(second[VAR],scalar[VAR]*slope+intercept,rtol=0,atol=1e-10)
    with pytest.raises(ValueError,match="second bias correction"):
        pipe.run_graph(replace(ctx,parameters=dict(fitted_state=state)),
            dict(nodes=[dyn,{**affine,"parents":["dynamic"]}],output="affine"),auto_bridge=False,allow_method_replanning=False)
