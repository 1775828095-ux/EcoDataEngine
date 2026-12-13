"""Same actual cubic / maximum / centre-mean model maps before independent station fitting."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write
from test_remediation50_cycle008_conservative_station import declare

V="precip"
APP="a-original-grid.nc"
OBS="b-surveyed-current.nc"
HIST="c-truly-older-grid.nc"
PRIOR="d-independent-earlier-station.nc"
TARGET="e-target-actual-geometry.nc"
LOCK="f-locked-acceptance.nc"
MODEL="untreated-weather-grid-133"
GAUGE="independent-surveyed-rain-138"
FILL=np.array([6,21,40])
CASES={
    "09-095":("spatial.xarray_max","fusion.station_grid_monthly_ratio","max"),
    "09-100":("spatial.xarray_cubic","fusion.station_grid_affine","cubic"),
    "10-003":("spatial.xarray_mean","fusion.station_grid_ratio","mean"),
    "10-018":("spatial.xarray_cubic","fusion.station_grid_ratio","cubic"),
}


def _numeric_covariate(d,mode,site,*,bypass=False):
    if bypass:
        return d[V].sel(lat=site[0],lon=site[1],method="nearest").values
    if mode=="cubic":
        return d[V].interp(lat=site[0],lon=site[1],method="cubic").values
    operation=np.mean if mode=="mean" else np.max
    return operation(d[V].values[:,:2,:2],axis=(1,2))


def fixture(folder,case,*,alt=False,a=0.,b=0.,explicit=False,bypass=False,fault=None):
    folder.mkdir()
    A,B,mode=CASES[case]
    n,h=(47,366) if alt else (46,365)
    start,older=("2025-10-01","2020-01-01") if alt else ("2024-03-01","2018-01-01")
    lat=np.array([24.75,25.25,25.75,26.25])+.03*alt
    lon=np.array([-108.25,-107.75,-107.25,-106.75])-.02*alt
    if mode=="cubic":
        lat=np.arange(6)*.4+24.3+.03*alt
        lon=np.arange(6)*.4-108.3-.02*alt
        site=(lat[2]+.14,lon[2]+.16)
        geo=dict(lat=np.array([-1.,0.,1.])*.37+site[0],lon=np.array([-1.,0.,1.])*.39+site[1])
    else:
        site=(lat[1]-.07,lon[1]-.07)
        geo=dict(lat=np.array([25.,26.])+.03*alt,lon=np.array([-108.,-107.])-.02*alt)
    cc=dict(lat=lat,lon=lon)
    def original(template,now):
        yy,xx=np.mgrid[:len(lat),:len(lon)]
        day=np.arange(len(template.time))[:,None,None]
        raw=8.1+.010*day+.33*(day%13)+.3*np.cos(.22*day+.25*xx)+.28*yy+.86*xx+.12*xx*yy
        if mode=="max":
            raw[:,0,0]+=2.8  # Sole maximum of the first true aggregation cell; not native nearest.
        if now:
            iy,ix=(3,2) if mode=="cubic" else (0,0)
            raw[6,iy,ix]+=a
        meta=dict(template[V].attrs,spatial_semantics="cell_mean" if mode=="max" else "grid_estimate",source_role="simulation")
        ds=template.drop_dims(["lat","lon"]).assign_coords(**cc).assign_attrs(source_role="simulation")
        ds[V]=(("time","lat","lon"),raw,meta)
        return declare(ds,cc,dict(lat=.5,lon=.5)) if mode!="cubic" else ds
    app=original(_write(folder,APP,MODEL,start,n,right=alt),True)
    hist=original(_write(folder,HIST,MODEL,older,h,right=alt,role="historical_simulation",link=MODEL),False)
    yn=_numeric_covariate(hist,mode,site)
    past_month=pd.DatetimeIndex(hist.time_bounds[:,0].values).month.to_numpy()
    now_month=pd.DatetimeIndex(app.time_bounds[:,0].values).month.to_numpy()
    # Earlier measured values are distinct from both model files and current
    # measured station data; B's measurement-only contrast is a new old cohort.
    y_train=1.18*yn + .87+.13*np.sin(np.arange(h)*.17) + b*(.23+.04*yn)
    if mode=="max":
        y_train=yn*(1.07+.022*past_month+b)
    source=GAUGE
    current=_write(folder,OBS,source,start,n,right=alt,station=True,role="observations",
                 station_id=source,link=MODEL,holes=tuple(FILL)).assign_coords(lat=[site[0]],lon=[site[1]])
    history=_write(folder,PRIOR,source,older,h,right=alt,station=True,role="training_reference",
                   station_id=source,link=source,values=y_train[:,None,None]).assign_coords(lat=[site[0]],lon=[site[1]])
    g=xr.Dataset(dict(geometry=(("lat","lon"),np.zeros((len(geo["lat"]),len(geo["lon"]))))),coords=geo,
         attrs=dict(crs="EPSG:4326",ecodata_resource_role="target_grid",ecodata_resource_for=MODEL,
                    ecodata_resource_variable=V,ecodata_resource_provenance="geometry"))
    if mode!="cubic":
        g=declare(g,geo,dict(lat=1.,lon=1.))
    # Production guard negatives use the same otherwise complete assets.
    if fault=="held":
        history.attrs["split"]="holdout"
    if fault=="geometry-crs":
        g.attrs["crs"]="EPSG:3857"
    if fault=="geometry-outside":
        g=g.assign_coords(lat=g.lat+.8)
    if fault=="wrong-station":
        current=current.assign_coords(lat=current.lat+.011)
        history=history.assign_coords(lat=history.lat+.011)
    if fault=="utc-mismatch":
        history.time_bounds.values[13,1]+=np.timedelta64(1,"h")
        history.time.encoding["units"]=history.time_bounds.encoding["units"]="hours since 1990-01-01"
    if fault=="prior-incomplete":
        hist[V].values[11,0,0]=np.nan
    if fault=="nonmodel":
        app.attrs["source_role"]="measured"
    if fault=="false-area":
        app[V].attrs["spatial_semantics"]="cell_mean"
        hist[V].attrs["spatial_semantics"]="cell_mean"
    if fault=="right-now-utc":
        app.attrs["time_basis"]="local"
    if fault=="missing-earlier-month":
        hist=hist.isel(time=slice(0,-31))
        history=history.isel(time=slice(0,-31)).assign_attrs(training_end=str(pd.Timestamp(hist.time.values[-1]).date()))
        hist.attrs["training_end"]=str(pd.Timestamp(hist.time.values[-1]).date())
    if fault=="geometry-ambiguous":
        g.to_netcdf(folder/"g-duplicate-approved-grid.nc")
    held=current.copy(deep=True)
    held[V].values[:]=11.+np.sin(np.arange(n))[:,None,None]
    held.attrs.update(source_id="held-exam-other-reference",split="holdout",ecodata_resource_role="acceptance")
    for fn,ds in ((APP,app),(HIST,hist),(OBS,current),(PRIOR,history),(TARGET,g),(LOCK,held)):
        ds.to_netcdf(folder/fn)
    scan,_=Scanner().scan(folder)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
         for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":[i for name,i in ids.items() if name!=LOCK]},{},{})
    nodes=[] if bypass else [dict(id="A",algorithm=A,parents=[ids[APP]],parameters={})]
    nodes.append(dict(id="B",algorithm=B,parents=[ids[APP] if bypass else "A"],parameters={}))
    opts=dict(graph=dict(nodes=nodes,output="B"))
    if explicit and not bypass:
        opts["resource_bindings"]={"target_grid":ids[TARGET]}
    row=field_workflow_option(opts,dict(id=f"native-model-{mode}-chronological-replay",field_workflow_protocol=protocol))
    if fault is None:
        expected_x=_numeric_covariate(app,mode,site,bypass=bypass)
        old_x=_numeric_covariate(hist,mode,site,bypass=bypass)
        if B.endswith("_monthly_ratio"):
            co=[float(y_train[past_month==k].sum()/old_x[past_month==k].sum()) for k in range(1,13)]
            expected=np.array(co)[now_month-1]*expected_x
        elif B.endswith("_affine"):
            expected=np.polyval(np.polyfit(old_x,y_train,1),expected_x)
        else:
            expected=y_train.sum()/old_x.sum()*expected_x
    else:
        expected=None
    return scan,row,current,expected,h


def selected(folder,case,**kwargs):
    scan,row,gauge,expected,h=fixture(folder,case,**kwargs)
    held_sha=lambda:sha256((folder/LOCK).read_bytes()).hexdigest()
    before=held_sha()
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]
    out=selected_result(scan,row)
    proof,=out["original_report"]
    assert proof["output_read_back"] and not proof.get("formal_acceptance")
    A,B,mode=CASES[case]
    fit=proof["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    replay=fit["historical_replay"]
    assert fit["training_pairs"]==h and fit["filled"]==3 and not fit["reference_used"]
    assert replay["application_labels_used_for_fitting"] is False
    assert replay["operations"]==([] if kwargs.get("bypass") else [A])
    if not kwargs.get("bypass"):
        a_info=next(r for r in proof["trace"] if r["operation"]==A)["outputs"]["field"]["metadata"]
        tag={"max":"cell_max","mean":"grid_estimate","cubic":"grid_estimate"}[mode]
        assert a_info["field_state"]["spatial_semantics"]==tag
        key={"max":"verified_modeled_extremum","mean":"modeled_sample_mean_support",
             "cubic":"verified_native_daily_cubic_centres"}[mode]
        assert replay[key]
    with xr.open_dataset(BytesIO(out["files"][0][1])) as nc:
        x=nc[V].values[:,0,0].copy()
        y=gauge[V].values[:,0,0]
        np.testing.assert_array_equal(x[np.isfinite(y)],y[np.isfinite(y)])
        np.testing.assert_array_equal(nc.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),FILL)
        np.testing.assert_allclose(x[FILL],expected[FILL],rtol=0,atol=3.e-8)
        assert nc[V].attrs["units"]=="mm/day" and nc[V].attrs["spatial_semantics"]=="point"
        if mode in {"max","cubic"} and not kwargs.get("bypass"):
            from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
            assert nc.attrs["source_role"]==nc[V].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
            assert "ecodata_resource_role" not in nc.attrs
            with pytest.raises(ValueError,match="measured provenance"):
                check_daily_station_parent(nc,V)
    assert held_sha()==before
    return x


@pytest.mark.parametrize("case",CASES)
@pytest.mark.parametrize("alt",[False,True])
def test_C9_same_live_A_is_replayed_on_real_older_grids_and_changes_only_actual_station_gaps(tmp_path,case,alt):
    opts=dict(alt=alt)
    x=selected(tmp_path/"base",case,**opts)
    p=selected(tmp_path/"only-A-non-nearest-model-cell",case,a=1.3,**opts)
    y=selected(tmp_path/"only-B-independent-older-measurement",case,b=.28,**opts)
    bare=selected(tmp_path/"bypass-real-A",case,bypass=True,**opts)
    bare_changed=selected(tmp_path/"bypass-with-same-non-nearest-A-change",case,bypass=True,a=1.3,**opts)
    np.testing.assert_array_equal(bare,bare_changed)
    np.testing.assert_array_equal(np.flatnonzero(abs(p-x)>2.e-8),[6])
    np.testing.assert_array_equal(np.flatnonzero(abs(y-x)>2.e-8),FILL)
    assert min(float(abs(p-x).max()),float(abs(y-x).max()),float(abs(bare-x).max()))>.03
    print("REM50C9 "+json.dumps(dict(original_id=case,alternate=alt,A_non_nearest_model_cell_only=float(abs(p-x).max()),
          B_independent_historical_station_only=float(abs(y-x).max()),bypass_difference=float(abs(bare-x).max()),
          raw_bypass_non_nearest_change_zero=True,onto_actual_gaps_only=True,n_prior_pairs=366 if alt else 365,
          actual_UTC_bounds=True,holdout_digest_unchanged=True,NC=True,desktop=True)))


@pytest.mark.parametrize("case,fault,reason",[
    ("09-095","held","Missing checked earlier"),("09-095","prior-incomplete","exact complete-cell"),
    ("09-095","missing-earlier-month","complete earlier UTC calendar"),
    ("09-100","geometry-crs","same-CRS"),("09-100","geometry-outside","interior"),
    ("09-100","wrong-station","unique actual cubic target"),("09-100","false-area","original bounded modeled"),
    ("10-018","utc-mismatch","interval"),("10-018","prior-incomplete","finite"),
    ("10-018","nonmodel","original bounded modeled"),("10-003","geometry-ambiguous","Multiple approved"),
    ("10-003","false-area","original model centre"),
])
def test_C9_exact_variants_never_weaken_role_time_or_geometry_protection(tmp_path,case,fault,reason):
    scan,row,*_=fixture(tmp_path/"wrong",case,fault=fault)
    verify(scan,[row]);assert not row["field_trial_passed"]
    assert reason.casefold() in row["field_trials"][-1]["failure"]["reason"].casefold(),row["field_trials"][-1]


@pytest.mark.parametrize("alt",[False,True])
def test_C9_mean_ratio_already_works_with_explicit_geometry(tmp_path,alt):
    x=selected(tmp_path/"manual-compatible-baseline","10-003",explicit=True,alt=alt)
    assert np.isfinite(x).all()

@pytest.mark.parametrize("case",["09-095","09-100","10-018"])
@pytest.mark.parametrize("alt",[False,True])
def test_C9_same_target_explicit_geometry_also_needs_the_new_scientific_replay(tmp_path,case,alt):
    x=selected(tmp_path/"explicit-real-geometry",case,explicit=True,alt=alt)
    assert np.isfinite(x).all()

def test_C9_crossed_small_input_and_output_cubic_geometry_is_refused_before_large_intermediate():
    from ecodata.algorithms.station_grid_native_cubic import checked_geometry

    lat=np.linspace(24.,26.,4);lon=np.linspace(-108.,-107.,4000)
    t=pd.date_range("2022-01-01",periods=2)
    a=xr.Dataset({V:(("time","lat","lon"),np.ones((2,len(lat),len(lon))),dict(
        units="mm/day",physical_variable="precipitation_amount",physical_definition="point rain daily total",
        temporal_semantics="accumulation",spatial_semantics="grid_estimate"))},
        coords=dict(time=t,lat=lat,lon=lon),attrs=dict(source_id=MODEL,source_role="simulation",crs="EPSG:4326"))
    b=xr.Dataset(coords=dict(lat=np.linspace(24.1,25.9,3300),lon=[-107.8,-107.2]),
                 attrs=dict(crs="EPSG:4326"))
    assert a[V].size<250000 and len(b.lat)*len(b.lon)*len(t)<250000
    with pytest.raises(ValueError,match="intermediate exceeds the reviewed native cell budget"):
        checked_geometry(a,b,V)
