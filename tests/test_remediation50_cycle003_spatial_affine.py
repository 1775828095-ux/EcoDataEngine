"""Real spatial output geometries, exact UTC and independent fixed station observations."""
from dataclasses import replace
from io import BytesIO
import hashlib,json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import cell_bounds

V="temperature"
AFFINE="bias.station_affine"
CONSERVATIVE="spatial.regrid.conservative"
CASES=(
    ("03-055","raster_task.spatial.bilinear"),
    ("03-065",CONSERVATIVE),("03-070","spatial.xarray_max"),
    ("03-090","spatial.bilinear"),("04-005","spatial.xarray_cubic"),
)

def execute(c,*nodes):
    g=dict(nodes=list(nodes),output=nodes[-1]["id"])
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)

def node(id,op,src="source:0",**opts):
    return dict(id=id,algorithm=op,parents=[src],parameters=opts)


def case(kind,*,alt=False,mode="scalar",a_only=0.,b_only=0.,fault=None):
    t=np.datetime64("2024-11-06T03:00:00" if alt else "2025-08-21T14:00:00","ns")
    lat0,x0=(34.1,117.2) if alt else (30.0,108.0)
    stride=.16 if alt else .12
    y=lat0+stride*np.arange(8);x=x0+stride*np.arange(8)
    i,j=np.indices((len(y),len(x)))
    base=281.5+.29*i+.185*j+.36*np.sin(i*.54+j*.8)+.109*i*j+.178*np.cos(i**1.37+j*.37)
    base[3:5,4:6]+=a_only
    if alt:base+=.26*np.cos(.75*i+.61*j)
    supports=kind in (CONSERVATIVE,"spatial.xarray_max")
    field_meta=dict(units="K",physical_variable="air_temperature",temporal_semantics="instantaneous",
                   spatial_semantics="cell_mean" if supports else "grid_estimate",data_kind="continuous",
                   time_basis="UTC",physical_definition="Native forecast screen-level air temperature")
    dataset=xr.Dataset({V:(("lat","lon"),base,field_meta)},coords=dict(lat=y,lon=x,
                       time=xr.DataArray(t,attrs=dict(time_basis="UTC"))),attrs=dict(crs="EPSG:4326",
                       time_basis="UTC",source_role="simulation",source_id="independent-original-temperature-grid"))
    if supports:dataset=cell_bounds(dataset,stride)
    if mode in {"singleton","two-times"}:
        dataset=dataset.expand_dims(time=[t] if mode=="singleton" else [t,t+np.timedelta64(1,"h")])
        dataset.time.attrs["time_basis"]="UTC"
        if supports:
            for axis in ("lat","lon"):
                n=dataset[axis].attrs["bounds"]
                dataset[n]=dataset[n].isel(time=0,drop=True)
    if fault=="interval":
        dataset["time_bounds"]=(("time","edge"),np.array([[t,t+np.timedelta64(1,"h")]]))
        dataset.time.attrs["bounds"]="time_bounds"
        dataset[V].attrs["temporal_semantics"]="interval_mean"
    if fault=="held-model":dataset.attrs["split"]="holdout"
    if fault=="raw-unknown-time":
        dataset.attrs.pop("time_basis")
        dataset.time.attrs.pop("time_basis")
        dataset[V].attrs.pop("time_basis")
    if fault=="derived-file":
        dataset.attrs.update(algorithm_id="temporal.semantic",source_role="model_estimate")
    if supports:
        ygoal=lat0+stride*(.5+2*np.arange(4)); xgoal=x0+stride*(.5+2*np.arange(4))
    else:
        ygoal=lat0+stride*(.45+1.39*np.arange(5))
        xgoal=x0+stride*(.32+1.47*np.arange(5))
    geometry=xr.Dataset(coords=dict(lat=ygoal,lon=xgoal),
             attrs=dict(crs="EPSG:4326",source_id="approved-grid-only-destination"))
    if supports:geometry=cell_bounds(geometry,stride*2)
    ky=np.array([.97,1.25,2.21,3.21,4.0,4.52,5.12,5.76])
    kx=np.array([.92,3.12,1.53,2.27,5.73,4.3,3.15,5.25])
    value=281.4+.31*ky+.27*kx+.12*ky*kx+.18*np.sin(kx*.8+ky*.67)
    if alt:value+=.32*np.cos(kx*.71+ky*.41)
    value[2:5]+=b_only
    sensors=["independent-fit-sensor-%d"%i for i in range(len(ky))]
    B=pd.DataFrame(dict(latitude=lat0+stride*ky,longitude=x0+stride*kx,
       station_id=sensors,value=value,variable="air_temperature",unit="K",qc_flag="VALID",
       source_role="measured",split="train",time=[pd.Timestamp(t).isoformat()+"Z"]*len(value)))
    B.attrs.update(source_id="original-independent-station-calibration-network",source_role="measured",
        crs="EPSG:4326",temporal_semantics="instantaneous",time_basis="UTC")
    if fault=="wrong-hour":B["time"]=[pd.Timestamp(t+np.timedelta64(17,"m")).isoformat()+"Z"]*len(value)
    if fault=="held":B.loc[2,"split"]="holdout"
    if fault=="reused":B.attrs["source_id"]=dataset.attrs["source_id"].upper()
    if fault=="other-unit":B["unit"]="Pa"
    if fault=="unknown-role":B.attrs["source_role"]="model_estimate"; B["source_role"]="model_estimate"
    if fault=="outside":B.loc[0,"longitude"]=xgoal.min()-stride*.15
    held=pd.DataFrame(dict(station_id=["held-X","held-Y"],value=[278.,277.]))
    hold_bytes=held.to_csv(index=False).encode()
    context=AlgorithmContext((EcoDataBundle(dataset),),V,"continuous",
             tuple(ygoal),tuple(xgoal),parameters=dict(target_grid=geometry,calibration_observations=B))
    return context,dataset,geometry,B,hold_bytes

def persisted(d):
    (_,raw),_=artifact(d,"spatial-background-affine-check.nc",V)
    with xr.open_dataset(BytesIO(raw)) as saved:
        np.testing.assert_array_equal(d[V],saved[V])
        np.testing.assert_array_equal(d.time,saved.time)

def collect_numeric(kind,*,alt=False,mode="scalar"):
    c,d,g,_,held=case(kind,alt=alt,mode=mode)
    a=node("a",kind)
    b=node("b",AFFINE,"a")
    before=execute(c,a).data.dataset
    r=execute(c,a,b)
    final=r.data.dataset
    assert final.time.ndim==0 and final.time.values==np.asarray(d.time).ravel()[0]
    proof=r.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert proof["scoped_calibration_observations"] is True and proof["training_count"]==8 and proof["reference_used"] is False
    p=before[V].values
    if p.ndim==3:p=p[0]
    np.testing.assert_allclose(final[V],p*proof["slope"]+proof["intercept"],rtol=0,atol=1e-9)
    ac=case(kind,alt=alt,mode=mode,a_only=1.4)[0]
    bc=case(kind,alt=alt,mode=mode,b_only=.8)[0]
    alteredA=execute(ac,a,b).data.dataset
    alteredB=execute(bc,a,b).data.dataset
    deltA=float(abs(alteredA[V]-final[V]).max())
    deltB=float(abs(alteredB[V]-final[V]).max())
    assert min(deltA,deltB)>.06
    # An actually fitted native-grid model with the same data and stations,
    # evaluated on the target centres, does not give the same fitted product.
    direct=replace(c,sources=(EcoDataBundle(d if d[V].ndim==2 else d.isel(time=0,drop=False)),),
            target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),
            parameters=dict(calibration_observations=c.parameters["calibration_observations"]))
    solo=execute(direct,node("direct",AFFINE)).data.dataset
    bypass=solo[V].interp(lat=g.lat,lon=g.lon)
    diff=float(abs(bypass-final[V]).max())
    assert diff>.02
    persisted(final);persisted(alteredA)
    assert hashlib.sha256(held).hexdigest()==hashlib.sha256(case(kind,alt=alt,mode=mode)[-1]).hexdigest()
    return dict(alternate=alt,mode=mode,A_only=float(deltA),B_only=float(deltB),bypass=float(diff),NC=True)


@pytest.mark.parametrize("ident,kind",CASES)
@pytest.mark.parametrize("alt",[False,True])
def test_actual_scalar_scope_native_a_b_independent_and_bypass(ident,kind,alt):
    val=collect_numeric(kind,alt=alt)
    print(json.dumps(dict(val,original_id=ident)))


@pytest.mark.parametrize("ident,kind",CASES)
@pytest.mark.parametrize("alt",[False,True])
def test_exact_singleton_uses_same_live_native_spatial_result(ident,kind,alt):
    val=collect_numeric(kind,alt=alt,mode="singleton")
    print(json.dumps(dict(val,original_id=ident)))


def area_mean(values,y):
    weight=np.diff(np.sin(np.deg2rad(y)),axis=1).ravel()
    out=np.empty((4,4))
    for i in range(4):
        for j in range(4):
            yy=2*i;xx=2*j
            block=values[yy:yy+2,xx:xx+2]
            out[i,j]=(block.mean(axis=1)*weight[yy:yy+2]).sum()/weight[yy:yy+2].sum()
    return out


@pytest.mark.parametrize("alt",[False,True])
def test_independent_local_station_affine_preserves_proved_original_area_means_to_real_target(alt):
    c,area,g,stations,hold=case(CONSERVATIVE,alt=alt)
    a=node("a",AFFINE)
    b=node("b",CONSERVATIVE,"a")
    x=execute(c,a)
    local=x.data.dataset
    whole=execute(c,a,b); y=whole.data.dataset
    target_bypass=execute(c,node("B-only",CONSERVATIVE)).data.dataset
    from ecodata.algorithms.spatial_affine_exact import VERIFY
    first=x.report["trace"][-1]["outputs"]["field"]["metadata"]["report"].get(VERIFY,{})
    proof=whole.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert first["uniform_affine_only"] and first["no_area_measurements_inferred"]
    assert proof["verified_calibrated_area_footprint"]
    assert y.attrs["source_role"]=="model_estimate"
    assert y[V].attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_allclose(y[V],area_mean(local[V].values,area.lat_bnds),rtol=0,atol=5e-8)
    assert float(abs(y[V]-target_bypass[V]).max())>.03
    changed=stations.copy(deep=True);changed.loc[2:5,"value"]+=.76
    moved=execute(replace(c,parameters={**c.parameters,"calibration_observations":changed}),a,b).data.dataset
    new=float(abs(moved[V]-y[V]).max()); assert new>.06
    np.testing.assert_array_equal(y.time,area.time)
    for ax in ("lat","lon"):
        local_bounds=area[ax+"_bnds"]
        target_bounds=g[ax+"_bnds"]
        np.testing.assert_array_equal(y[y[ax].attrs["bounds"]],target_bounds)
        assert abs(float(local_bounds.min())-float(target_bounds.min()))<1e-10
        assert abs(float(local_bounds.max())-float(target_bounds.max()))<1e-10
    def integrated(d,f):
        latitude=np.diff(np.sin(np.deg2rad(f.lat_bnds)),axis=1).ravel()
        longitude=np.diff(np.deg2rad(f.lon_bnds),axis=1).ravel()
        return float(np.sum(d[V].values*latitude[:,None]*longitude[None,:]))
    residual=abs(integrated(local,area)-integrated(y,g))
    assert residual<1e-12
    persisted(y)
    print(json.dumps(dict(original_id="03-067",alternate=alt,A_actual_station_only_moves_B_K=new,
                          without_A_difference_K=float(abs(y[V]-target_bypass[V]).max()),
                          spherical_area_conservation_residual=float(residual),modeled_not_observed=True,NC=True)))


@pytest.mark.parametrize("fault,reason",[
    ("just-centres","requires cell_mean"),("forged-saved-area","explicit CF source|verified areal support"),
    ("moved-area","spatial bounds|verified areal support"),("protected","protected|held"),
    ("actual-different-hour","times differ"),("same-identity","verified areal support"),
    ("extrapolated-extent","target footprint extends"),
])
def test_station_samples_do_not_create_unsupported_areal_handoff(fault,reason):
    c,x,g,stations,_=case(CONSERVATIVE)
    if fault=="just-centres":x[V].attrs["spatial_semantics"]="grid_estimate"
    if fault=="forged-saved-area":
        x=x.drop_vars(["lat_bnds","lon_bnds"])
        x.lat.attrs.pop("bounds");x.lon.attrs.pop("bounds")
    if fault=="moved-area":x.lat_bnds.values[0,0]-=.06
    if fault=="protected":
        stations=stations.assign(split="holdout")
        c=replace(c,parameters={**c.parameters,"calibration_observations":stations})
    if fault=="actual-different-hour":
        stations=stations.assign(time=[pd.Timestamp(x.time.values+np.timedelta64(19,"m")).isoformat()+"Z"]*len(stations))
        c=replace(c,parameters={**c.parameters,"calibration_observations":stations})
    if fault=="same-identity":
        stations.attrs["source_id"]=x.attrs["source_id"].upper()
    if fault=="extrapolated-extent":
        g=g.assign_coords(lon=g.lon+.12)
        g=cell_bounds(g,.24)
        c=replace(c,target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    with pytest.raises(DAGError,match=reason):
        execute(replace(c,sources=(EcoDataBundle(x),)),node("a",AFFINE),node("b",CONSERVATIVE,"a"))


@pytest.mark.parametrize("ident,kind",CASES)
@pytest.mark.parametrize("fault,why",[
    ("wrong-hour","times differ"),("held","held|protected"),("reused","independently identified"),
    ("other-unit","(?i)unit"),("unknown-role","independently identified"),
    ("outside","cover every station|extrapolation"),
    ("held-model","modeled temperature"),
    ("raw-unknown-time","actual verified UTC|verified UTC"),
    ("derived-file","actual live spatial parent"),
    ("two-times","one actual verified UTC|single labelled"),
    ("interval","instant|interval"),
])
def test_live_spatial_affine_rejects_implicit_dates_unknown_roles_or_scoring(ident,kind,fault,why):
    shape="two-times" if fault=="two-times" else "singleton"
    c,*_=case(kind,mode=shape,fault=fault)
    with pytest.raises(DAGError,match=why):
        execute(c,node("a",kind),node("b",AFFINE,"a"))


def test_saved_supported_affine_field_cannot_forge_live_area_receipt(tmp_path):
    c,raw,g,b,_=case(CONSERVATIVE)
    standalone=execute(c,node("single_A",AFFINE)).data.dataset
    assert standalone[V].attrs["spatial_semantics"]=="cell_mean"
    assert standalone.attrs["modelled_cell_mean_under_uniform_station_affine"]=="verified_live"
    standalone.to_netcdf(tmp_path/"old-affine.nc")
    with xr.open_dataset(tmp_path/"old-affine.nc") as d:
        loaded=replace(c,sources=(EcoDataBundle(d.load()),))
        with pytest.raises(DAGError,match="not an unreviewed detached"):
            execute(loaded,node("B",CONSERVATIVE))
        # The earlier repeat-fit gate now stops this before the conservative
        # operation can even consider whether its footprint is legitimate.
        with pytest.raises(DAGError,match="second bias correction to a calibrated product"):
            execute(loaded,node("duplicate-fit",AFFINE),node("B",CONSERVATIVE,"duplicate-fit"))


@pytest.mark.parametrize("ident,kind",CASES)
def test_desktop_singleton_still_cannot_claim_formal_locked_acceptance(tmp_path,ident,kind):
    from ecodata.desktop.field_workflows import verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.io.structures import table_dataset

    c,d,geom,obs,_=case(kind,mode="singleton")
    d.to_netcdf(tmp_path/"a-original-model.nc")
    z=table_dataset(obs,crs="EPSG:4326").assign_attrs({**obs.attrs,"ecodata_resource_role":"calibration_observations",
          "ecodata_resource_for":d.attrs["source_id"],"ecodata_resource_variable":V,
          "ecodata_resource_provenance":"measured"})
    z.to_netcdf(tmp_path/"b-independent-stations.nc")
    geom.assign(geometry=(("lat","lon"),np.zeros((geom.sizes["lat"],geom.sizes["lon"])))).to_netcdf(tmp_path/"c-geometry.nc")
    scan,_=Scanner().scan(tmp_path)
    ids={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"] in (V,"value","geometry"))
         for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    graph=dict(nodes=[node("a",kind,ids["a-original-model.nc"]),node("b",AFFINE,"a")],output="b")
    row=field_workflow_option(dict(graph=graph,resource_bindings={"target_grid":ids["c-geometry.nc"]}),
                              dict(id="scoped-measured-affine-at-original-UTC",field_workflow_protocol=protocol))
    verify(scan,[row])
    assert not row["field_trial_passed"]
    assert "共同、未使用的验收日只有 1 天，需要至少 5 天" in repr(row["field_trials"][-1].get("failure"))
    assert not row.get("acceptance_score")
    print(json.dumps(dict(original_id=ident,desktop_singleton_formal_gate=True)))
