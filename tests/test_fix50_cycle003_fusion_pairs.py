"""Exact physical rows of remediation cycle 003's scoped fusion lane."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch053_monthly_xclim_detail_native_area import bounded
from test_raster_interpolated_support import physical_source,V as VARTEMP
from test_fix50_cycle001_fusion_pairs import controlled_sigma

Q="downscale.qp"
W="fusion.uncertainty_weighted"
M="fusion.primary_weighted_mean"
C="raster_task.coarse_consistency"
N="spatial.nearest"
BIL="raster_task.spatial.bilinear"

def log(row,**extra):print(json.dumps(dict(original_id=row,**extra),ensure_ascii=False))

def swap(c,*rows):return replace(c,sources=tuple(EcoDataBundle(d) for d in rows))

def base_grid(support="cell_mean"):
    d=physical_source("cell_mean").assign_attrs(source_id="original identified native model",source_role="model_estimate")
    d[VARTEMP].attrs.update(physical_definition="continuous one-hour mean surface dry-bulb temperature",
                           source_role="model_estimate",spatial_semantics=support)
    return d

def spatial_case(method):
    physical=method in {"spatial.conservative","spatial.xarray_min"}
    d=base_grid("cell_mean" if physical else "grid_estimate")
    if not physical:
        for ax in ("lat","lon"):
            n=d[ax].attrs.pop("bounds",None)
            if n:d=d.drop_vars(n)
    y=np.arange(31.25,33.,.5)
    x=np.arange(-105.75,-104.,.5)
    raw_target=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved difference in support geometry"))
    target=bounded(raw_target) if physical else raw_target
    c=AlgorithmContext((EcoDataBundle(d),),VARTEMP,"continuous",tuple(y),tuple(x),
                       parameters={"target_grid":target},model_constraints={"unit":"K","nonnegative":True})
    a=("actual_numeric_A",method,["source:0"],{})
    return c,d,a,target

SIGMA_CASES=[
    ("03-053","spatial.conservative"),
    ("03-058","spatial.nearest"),
    ("04-008","raster_task.pchip"),
    ("04-013","spatial.xarray_min"),
    ("04-018","spatial.bilinear"),
]

@pytest.mark.parametrize(("row","method"),SIGMA_CASES)
def test_native_spatial_complete_graph_uses_distinct_earlier_same_recipe_sigmas(row,method):
    c,raw,a,target=spatial_case(method);v=c.variable
    ato=run(c,graph(a)).data.dataset
    assert ato[v].dims==("lat","lon") and ato[v].shape==(4,4)
    initial_clock=raw.time.values
    p0,p1=np.indices(raw[v].shape)
    y,x=target.lat.values,target.lon.values
    T=276.2+.19*p0+.27*p1+.022*p0*p1
    if method=="spatial.xarray_min":
        truth=T.reshape(4,2,4,2).min(axis=(1,3))
        assert ato[v].attrs["spatial_semantics"]=="cell_min"
        for coord in ("lat","lon"):
            name=ato[coord].attrs["bounds"]
            np.testing.assert_array_equal(ato[name],target[name])
    elif method=="spatial.conservative":
        ay=overlap_weights(grid_edges(raw,"lat"),grid_edges(target,"lat"),True)
        ax=overlap_weights(grid_edges(raw,"lon"),grid_edges(target,"lon"))
        truth=ay@T@ax.toarray().T
        assert ato[v].attrs["spatial_semantics"]=="cell_mean"
    else:
        lat,lon=np.meshgrid(y,x,indexing="ij")
        iy,ix=(lat-raw.lat.values[0])/.25,(lon-raw.lon.values[0])/.25
        truth=276.2+.19*iy+.27*ix+.022*iy*ix
    errors_a=[];errors_b=[]
    diag=np.indices(truth.shape).sum(axis=0)
    for i in range(12):
        before=raw.copy(deep=True).assign_coords(time=initial_clock-np.timedelta64(500+i,"D"))
        before.time.attrs.update(raw.time.attrs)
        before.time_bounds.values[:]-=np.timedelta64(500+i,"D")
        before[v].values[:]=T+np.random.default_rng(87133+i).normal(0,.31+.005*p0+.008*p1)
        model=run(swap(c,before),graph(a)).data.dataset
        errors_a.append(model[v].values-truth)
        errors_b.append(np.random.default_rng(310071+i).normal(0,.56+.025*diag,truth.shape))
    sa=np.std(errors_a,axis=0,ddof=1);sb=np.std(errors_b,axis=0,ddof=1)
    peer=ato.copy(deep=True).assign_attrs(source_id="distinct original second equal-quantity model",source_role="model_estimate")
    for declaration in ("algorithm_id","algorithm_backend"):
        peer.attrs.pop(declaration,None)
    peer[v].values[:]=truth+.091*diag+np.random.default_rng(44007).normal(0,sb)
    peer["uncertainty"]=peer[v].copy(data=sb).assign_attrs(units="K",uncertainty_kind="standard_deviation",
                                                          uncertainty_for_variable=v)
    sig=controlled_sigma(ato,v,sa,source_id=raw.attrs["source_id"],producer=method,
                         calibration_end=str(np.datetime_as_string(initial_clock-np.timedelta64(499,"D"))))
    c=replace(swap(c,raw,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(sig,)})
    b=("actual_inverse_variance",W,[a[0],"source:1"],{})
    full=graph(a,b)
    vout=run(c,full).data.dataset
    predicted=(ato[v]/sa**2+peer[v]/sb**2)/(sa**-2+sb**-2)
    np.testing.assert_allclose(vout[v],predicted,atol=1e-10,rtol=0)
    revised=raw.copy(deep=True);revised[v].values[2:4,2:4]+=.98
    alternate=peer.copy(deep=True);alternate[v].values[2,2]+=2.35
    da=float(abs(run(swap(c,revised,peer),full).data.dataset[v]-vout[v]).max())
    db=float(abs(run(swap(c,raw,alternate),full).data.dataset[v]-vout[v]).max())
    assert min(da,db)>.025
    for bad,msg in [
        (sig.assign_attrs(partition="holdout"),"Held-out"),
        (sig.assign_attrs(calibration_end="2035-01-01"),"precede"),
        (sig.assign_coords(lat=sig.lat+.019),"coordinate labels"),
    ]:
        with pytest.raises(DAGError,match=msg):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":(bad,)}),full)
    with pytest.raises(DAGError,match="Missing evidenced|缺少"):
        run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":()}),full)
    if method=="spatial.xarray_min":
        np.testing.assert_array_equal(
            ato[v],raw[v].values.reshape(4,2,4,2).min(axis=(1,3)))
        changed=sig.copy(deep=True)
        changed[changed.lat.attrs["bounds"]].values[1,0]+=.038
        with pytest.raises(DAGError,match="matching interval and cell bounds"):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":(changed,)}),full)
        wrong_clock=sig.copy(deep=True).assign_coords(time=sig.time+np.timedelta64(17,"m"))
        wrong_clock.time.attrs.update(sig.time.attrs)
        with pytest.raises(DAGError,match="coordinate labels|scalar time"):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":(wrong_clock,)}),full)
        archived=swap(c,ato,peer)
        with pytest.raises(DAGError,match="live numerical provenance"):
            run(archived,graph((b[0],b[1],["source:0","source:1"],{})))
        wrong_grid=target.copy(deep=True)
        wrong_grid[wrong_grid.lat.attrs["bounds"]].values[1,0]+=.015
        with pytest.raises(DAGError,match="complete target-bin bounds"):
            run(replace(c,parameters={**c.parameters,"target_grid":wrong_grid}),full)
    netcdf(vout,v)
    if "time_bounds" in ato:
        np.testing.assert_array_equal(vout.time_bounds,ato.time_bounds)
    log(row,A_only_K=da,B_only_K=db,prior_independent_error_runs=len(errors_a),
        uncertainty_is_same_operator_same_support=True,negative=["held or future error","different geometry","missing exact sigma"],netcdf=True)


def test_03_063_actual_bilinear_and_independent_peer_on_exact_same_epoch_and_support():
    c,src,a,_=spatial_case(BIL);v=c.variable
    before=run(c,graph(a)).data.dataset
    i,j=np.indices(before[v].shape)
    other=before.copy(deep=True).assign_attrs(source_id="independent physically matched dry-bulb model")
    other[v].values[:]=281.7+.33*i+.12*j+.051*i*j
    c=swap(c,src,other)
    b=("model_mix",M,[a[0],"source:1"],{"primary_index":0,"primary_share":.74})
    final=graph(a,b)
    out=run(c,final).data.dataset
    np.testing.assert_allclose(out[v],.74*before[v]+.26*other[v],atol=1e-10,rtol=0)
    m=src.copy(deep=True);m[v].values[2:4,2:4]+=.81
    pr=other.copy(deep=True);pr[v].values[0,1]+=.75
    da=float(abs(run(swap(c,m,other),final).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,src,pr),final).data.dataset[v]-out[v]).max())
    wrong=other.copy(deep=True);wrong[v].attrs["temporal_semantics"]="accumulation"
    with pytest.raises(DAGError,match="temporal_semantics"):
        run(swap(c,src,wrong),final)
    with pytest.raises(DAGError,match="scalar time"):
        run(swap(c,src,other.assign_coords(time=other.time+np.timedelta64(17,"m"))),final)
    assert min(da,db)>.02
    netcdf(out,v)
    log("03-063",A_only_K=da,B_only_K=db,negative=["wrong temporal semantics","wrong scalar UTC"],netcdf=True)


def make_affine():
    from test_fix50_cycle001_fusion_pairs import _station_ratio_cycle

    c,app,gauge,peer,a,b,holes=_station_ratio_cycle()
    v=c.variable
    earlier=c.parameters["prior_resources"]["training_reference"].copy(deep=True)
    earlier[v].values[:]+=2.13 # Intercept is substantive; do not test affine with mere scaling.
    p={**c.parameters,"prior_resources":{**c.parameters["prior_resources"],"training_reference":earlier}}
    aa=(a[0],"fusion.station_grid_affine",a[2],a[3])
    return replace(c,parameters=p),app,gauge,peer,aa,b,holes


def test_03_098_affine_ordinary_desktop_and_registered_preserve_true_observations(tmp_path):
    from io import BytesIO
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner

    c,app,gauge,peer,a,b,holes=make_affine();v=c.variable
    original=gauge[v].values.ravel()
    observed=np.isfinite(original)
    aff=run(c,graph(a)).data.dataset
    expected=1.62*app[v].values[holes,3,3]+2.13
    np.testing.assert_allclose(aff[v].values.ravel()[holes],expected,atol=1e-9,rtol=0)
    result=run(c,graph(a,b));end=result.data.dataset
    np.testing.assert_array_equal(end[v].values.ravel()[observed],original[observed])
    np.testing.assert_allclose(end[v].values.ravel()[holes],.71*expected+.29*peer[v].values.ravel()[holes],atol=1e-9,rtol=0)
    assert backend_report(result,M)["blended_only_recovered_modeled_days"]==2
    alternate=peer.copy(deep=True);alternate[v].values[holes[-1],0,0]+=.99
    onlyb=run(swap(c,app,gauge,alternate),graph(a,b)).data.dataset
    only_b=(onlyb[v]-end[v]).values.ravel()
    assert only_b[holes[-1]]==pytest.approx(.29*.99) and np.flatnonzero(only_b).tolist()==[holes[-1]]
    for bad in (peer.assign_attrs(partition="holdout"),
                peer.assign_attrs(source_id=app.attrs["source_id"].upper()),
                peer.assign_attrs(station_id="different original station")):
        with pytest.raises(ValueError):
            run(swap(c,app,gauge,bad),graph(a,b))

    def desktop(folder,move=0.):
        folder.mkdir()
        current=app.copy(deep=True);current[v].values[holes[0],3,3]+=move
        f={"a-app-native-grid.nc":current,"b-original-gauge.nc":gauge,
           "c-earlier-modeled.nc":c.parameters["prior_resources"]["historical_simulation"],
           "d-earlier-gauge.nc":c.parameters["prior_resources"]["training_reference"],
           "e-original-independent-peer.nc":peer}
        for name,d in f.items():d.to_netcdf(folder/name)
        scan,_=Scanner().scan(folder)
        ids={row["name"]:next(f"D{i}.F{j}" for j,z in enumerate(row["fields"],1) if z["name"]==v)
             for i,row in enumerate(scan["rows"],1)}
        protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
        g=graph((a[0],a[1],[ids["a-app-native-grid.nc"]],a[3]),
                (b[0],b[1],[a[0],ids["e-original-independent-peer.nc"]],b[3]))
        row=field_workflow_option(dict(graph=g,variable=v),dict(id="actual-affine-to-primary",
                                   field_workflow_protocol=protocol))
        verify(scan,[row])
        assert row["field_trial_passed"],[(x.get("failure") or {}).get("reason") for x in row["field_trials"]]
        payload=selected_result(scan,row)
        receipt,=payload["original_report"]
        assert [x["algorithm"] for x in receipt["executed_graph"]["nodes"]]==[a[1],b[1]]
        assert receipt["output_read_back"] and "formal_acceptance" not in receipt
        with xr.open_dataset(BytesIO(payload["files"][0][1])) as got:
            np.testing.assert_array_equal(got.time_bounds,gauge.time_bounds)
            np.testing.assert_array_equal(got[v].values.ravel()[observed],original[observed])
            np.testing.assert_array_equal(np.flatnonzero(got[got[v].attrs["recovery_mask"]]),holes)
            return got[v].values.ravel().copy()
    d0=desktop(tmp_path/"same_support")
    d1=desktop(tmp_path/"A_donor_changed",1.35)
    diff=d1-d0
    assert diff[holes[0]]==pytest.approx(.71*1.62*1.35)
    assert np.flatnonzero(diff).tolist()==[holes[0]]
    netcdf(end,v)
    log("03-098",A_only=float(diff[holes[0]]),B_only=float(only_b[holes[-1]]),retained_gauge_days=int(observed.sum()),
        blended_only_modeled_days=holes.tolist(),earlier_affine_intercept=2.13,
        desktop_ordinary_given_two_nodes=True,negative=["held forecast","duplicate raw contributor","other station"],netcdf=True)


def test_03_062_live_metpy_centres_produce_estimated_areas_under_independent_observed_coarse():
    raw=base_grid();v=VARTEMP
    y=np.arange(31.25,33.,.5);x=np.arange(-105.75,-104.,.5)
    j,k=np.indices((2,2))
    coarse=bounded(xr.Dataset({v:(("lat","lon"),281.8+.49*j+.24*k,
                      dict(raw[v].attrs,source_role="measured")),"time_bounds":raw.time_bounds.variable},
                   coords=dict(lat=y.reshape(2,2).mean(1),lon=x.reshape(2,2).mean(1),time=raw.time),
                   attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="measured",
                              source_id="separate observed native coarse temperature instrument")))
    fine=bounded(xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="actual finely delineated target")))
    p={"target_grid":fine,"coarse_reference":coarse}
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(y),tuple(x),parameters=p,
                       model_constraints={"unit":"K","nonnegative":True})
    a=("linear_means_as_centres","raster_task.station.metpy_linear",["source:0"],{})
    b=("true_coarse_area","raster_task.coarse_consistency",[a[0]],{})
    prior=run(c,graph(a)).data.dataset
    assert prior[v].attrs["spatial_semantics"]=="grid_estimate"
    result=run(c,graph(a,b));out=result.data.dataset
    assert backend_report(result,C)["actual_metpy_only_as_soft_prior"]
    ly=overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),True)
    lx=overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon"))
    area=lambda field:ly@field[v].values@lx.toarray().T
    np.testing.assert_allclose(area(out),coarse[v],atol=1e-7,rtol=0)
    alt=raw.copy(deep=True);alt[v].values[2:4,2:4]+=.76
    indep=coarse.copy(deep=True);indep[v].values[0,1]+=.61
    aa=run(swap(c,alt),graph(a,b)).data.dataset
    bb=run(replace(c,parameters={**p,"coarse_reference":indep}),graph(a,b)).data.dataset
    da=float(abs(aa[v]-out[v]).max());db=float(abs(bb[v]-out[v]).max())
    assert min(da,db)>.06
    np.testing.assert_allclose(area(aa),coarse[v],atol=1e-7,rtol=0)
    np.testing.assert_allclose(area(bb),indep[v],atol=1e-7,rtol=0)
    for bad in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_id=raw.attrs["source_id"]),
                coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m"))):
        with pytest.raises(DAGError):run(replace(c,parameters={**p,"coarse_reference":bad}),graph(a,b))
    with pytest.raises(DAGError,match="support"):
        run(swap(c,prior),graph((b[0],b[1],["source:0"],{})))
    netcdf(out,v)
    log("03-062",A_only_K=da,B_only_K=db,measured_coarse_error_K=float(abs(area(out)-coarse[v]).max()),
        metpy_center_is_not_areal_measurement=True,negative=["wrong/held/reused coarse","detached forecast"],netcdf=True)


def test_03_095_live_nearest_initial_grid_and_true_measured_coarse_are_separate():
    from test_batch032_idw_centre_not_qp_area import source

    c=source();d=c.sources[0].dataset.copy(deep=True);v=c.variable
    d[v].attrs.update(spatial_semantics="grid_estimate",source_role="simulation")
    y=np.linspace(d.lat.values[0]+.04,d.lat.values[-1]-.04,6)
    x=np.linspace(d.lon.values[0]+.04,d.lon.values[-1]-.04,6)
    t=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved nearest sample centres"))
    fine=bounded(t.assign_attrs(source_id="separate approved area geometry"))
    i,j=np.indices((3,3))
    coarse=bounded(xr.Dataset({v:(("lat","lon"),c.observations.value.mean()+.41*i-.33*j,
                         dict(d[v].attrs,spatial_semantics="cell_mean",source_role="measured"))},
                   coords=dict(lat=y.reshape(3,2).mean(1),lon=x.reshape(3,2).mean(1),time=d.time),
                   attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="measured",source_id="original purely measured coarse cells")))
    p={**c.parameters,"target_grid":t,"coarse_reference":coarse,"qp_area_target_grid":fine,
       "alpha":13.0,"beta":2.1,"gamma":.31}
    c=replace(swap(c,d),target_lat=tuple(y),target_lon=tuple(x),parameters=p)
    a=("actual_nearest",N,["source:0"],{})
    b=("verified_qp",Q,[a[0]],{})
    result=run(c,graph(a,b));out=result.data.dataset
    assert backend_report(result,Q)["actual_nearest_used_only_as_soft_QP_prior"]
    wy=overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),True)
    wx=overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon"))
    area=lambda z:wy@z[v].values.squeeze()@wx.toarray().T
    np.testing.assert_allclose(area(out),coarse[v],atol=1e-7,rtol=0)
    alt=d.copy(deep=True);alt[v].values[2,3]+=.93
    aa=run(swap(c,alt),graph(a,b)).data.dataset
    obs=c.observations.copy(deep=True);obs.loc[obs.index[5:9],"value"]+=1.12
    bb=run(replace(c,observations=obs),graph(a,b)).data.dataset
    da=float(abs(aa[v]-out[v]).max());db=float(abs(bb[v]-out[v]).max())
    assert min(da,db)>.02
    for z in (aa,bb):np.testing.assert_allclose(area(z),coarse[v],atol=1e-7,rtol=0)
    for bad in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_role="model_estimate"),
                coarse.assign_coords(time=coarse.time+np.timedelta64(27,"m"))):
        with pytest.raises(DAGError,match="independent actual"):
            run(replace(c,parameters={**p,"coarse_reference":bad}),graph(a,b))
    detached=run(c,graph(a)).data.dataset
    with pytest.raises(DAGError):
        run(swap(c,detached),graph((b[0],b[1],["source:0"],{})))
    netcdf(out,v)
    log("03-095",A_only_K=da,B_only_K=db,measured_coarse_error_K=float(abs(area(out)-coarse[v]).max()),
        original_measured_coarse_only=True,negative=["wrong UTC / held / modeled coarse","detached nearest output"],netcdf=True)


@pytest.mark.parametrize("check_bad",[False,True],ids=["physical_positive","physical_alias_negatives"])
def test_03_068_same_modeled_site_uses_distinct_early_gauge_fit_and_peer(check_bad):
    from test_batch025_extreme_preserve_roles_and_real_fallback import data,V

    app,old,gauge,other=data();v=V
    coefficient=float(gauge[v].sum()/old[v].sum())
    assert gauge.attrs["source_id"]!=app.attrs["source_id"]==old.attrs["source_id"]
    assert gauge.time_bounds.values[-1,1]<app.time_bounds.values[0,0]
    state=xr.Dataset(dict(mean_ratio=xr.DataArray(coefficient)),attrs=dict(
        calibration_source_id=app.attrs["source_id"],training_end=str(old.time.values[-1]),split="train",unit="mm"))
    c=AlgorithmContext(tuple(EcoDataBundle(d) for d in (app,other)),v,"continuous",
                       parameters={"fitted_state":state},model_constraints={"nonnegative":True,"unit":"mm"})
    a=("earlier_daily_ratio","bias.prior_series_ratio",["source:0"],{})
    b=("distinct_model_primary",M,[a[0],"source:1"],dict(primary_index=0,primary_share=.77))
    flow=graph(a,b)
    out=run(c,flow).data.dataset
    np.testing.assert_allclose(out[v],.77*coefficient*app[v]+.23*other[v],atol=1e-10,rtol=0)
    ch=app.copy(deep=True);ch[v].values[19]+=.88
    oth=other.copy(deep=True);oth[v].values[42]+=1.1
    da=(run(swap(c,ch,other),flow).data.dataset[v]-out[v]).values
    db=(run(swap(c,app,oth),flow).data.dataset[v]-out[v]).values
    assert np.flatnonzero(da).tolist()==[19] and np.flatnonzero(db).tolist()==[42]
    assert da[19]==pytest.approx(.77*coefficient*.88) and db[42]==pytest.approx(.23*1.1)
    netcdf(out,v)
    if check_bad:
        wrong=other.assign_coords(lat=other.lat+.014)
        for bad in (wrong,other.assign_attrs(source_id=app.attrs["source_id"].upper()),
                    other.assign_attrs(partition="holdout"),other.assign_attrs(source_role="measured")):
            with pytest.raises(DAGError):
                run(swap(c,app,bad),flow)
        wrong=state.assign_attrs(training_end="2035-01-01")
        with pytest.raises(DAGError,match="precede"):
            run(replace(c,parameters={"fitted_state":wrong}),flow)
        assert "uncertainty_covariance_assumption" not in out.attrs
    log("03-068",qualified_negatives=check_bad,A_only_mm=float(da[19]),B_only_mm=float(db[42]),earlier_measured_fit_days=len(old.time),
        used_current_measured_values=False,netcdf=True)
