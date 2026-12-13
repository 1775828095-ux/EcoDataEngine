"""Complete nested model-cell extrema are empirical covariates, never station truth."""
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify, selected_result
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

PAIRS=(
    ("01-052", "spatial.xarray_min", "fusion.station_grid_monthly_ratio", np.min),
    ("01-057", "spatial.xarray_max", "fusion.station_grid_affine", np.max),
)
V="precip"


def setup(path, row, *, move=0., obs_move=0., alt=False, bad=None):
    ident, A, B, reducer = row
    path.mkdir()
    actual_year="2023" if alt else "2025"
    historical_year="2020" if alt else "2019"
    actual_day=actual_year+"-05-01"
    history_day=historical_year+"-01-01"
    nt, nh=48, 366 if alt else 365
    right=bool(alt)
    yy,xx=np.mgrid[:4,:4]
    gradient=.49*yy+.63*xx+.09*yy*xx
    lat,lon=np.array([24.75,25.25,25.75,26.25]),np.array([-108.25,-107.75,-107.25,-106.75])
    def bounds(ds,width):
        for axis in ("lat","lon"):
            coordinate=ds[axis].values
            name=axis+"_bounds"
            ds[name]=((axis,"edge"),np.column_stack((coordinate-width/2,coordinate+width/2)))
            ds[axis].attrs["bounds"]=name
        return ds
    def build(ds,app=False):
        original=ds[V]
        t=np.arange(len(ds.time))
        daily=4.7+.013*t+.6*np.sin(.19*t)+.16*(t%11) + (.3 if alt else 0.)
        result=ds.drop_dims(["lat","lon"]).assign_coords(lat=lat,lon=lon)
        values=daily[:,None,None]+gradient
        if app:
            y,x=(0,0) if reducer is np.min else (1,1)
            values[8,y,x]+=move
        result[V]=(("time","lat","lon"),values,original.attrs)
        return bounds(result.assign_attrs(source_role="simulation"),.5)
    cur=build(_write(path,"a-grid.nc","history-native-model",actual_day,nt,right=right),app=True)
    history=build(_write(path,"c-grid-history.nc","history-native-model",history_day,nh,right=right,
                        role="historical_simulation",link="history-native-model"))
    exact=reducer(cur[V].values[:,:2,:2],axis=(1,2))
    old=reducer(history[V].values[:,:2,:2],axis=(1,2))
    current_month=pd.DatetimeIndex(cur.time_bounds[:,0].values).month.to_numpy()
    previous_month=pd.DatetimeIndex(history.time_bounds[:,0].values).month.to_numpy()
    def mapping(values, months):
        if reducer is np.min:
            return values*(1.20+.018*months+obs_move)
        return values*1.37+2.1+obs_move
    prior_truth=mapping(old,previous_month)
    expected=mapping(exact,current_month)
    gauge=_write(path,"b-measured-station.nc","independent-gauge",actual_day,nt,right=right,station=True,
                 station_id="local-gauge-extrema-01",role="observations",link="history-native-model",holes=(8,21,40))
    prior_gauge=_write(path,"d-measured-history.nc","independent-gauge",history_day,nh,right=right,station=True,
                 station_id="local-gauge-extrema-01",role="training_reference",link="independent-gauge",
                 values=prior_truth[:,None,None])
    site={"lat":[25.18],"lon":[-107.82]}
    gauge=gauge.assign_coords(**site).assign_attrs(ecodata_resource_provenance="measured")
    gauge[V].attrs["ecodata_resource_provenance"]="measured"
    prior_gauge=prior_gauge.assign_coords(**site)
    target=bounds(xr.Dataset({"geometry":(("lat","lon"),np.zeros((2,2)))},
              coords={"lat":[25.,26.],"lon":[-108.,-107.]},attrs={"crs":"EPSG:4326"}),1.)
    if bad=="nonmodel":
        cur.attrs["source_role"]="measured"
    if bad=="earlier_child_missing":
        history[V].values[87,0,0]=np.nan
    if bad=="off-grid":
        gauge=gauge.assign_coords(lon=[-109.2])
        prior_gauge=prior_gauge.assign_coords(lon=[-109.2])
    if bad=="wrong-clock":
        prior_gauge.time_bounds.values[10,0]+=np.timedelta64(1,"h")
    if bad=="reserved":
        prior_gauge.attrs["split"]="holdout"
    if bad=="same-original":
        gauge.attrs["source_id"]=prior_gauge.attrs["source_id"]="history-native-model"
        prior_gauge.attrs["ecodata_resource_for"]="history-native-model"
    if bad=="boundary":
        gauge=gauge.assign_coords(lat=[25.5]); prior_gauge=prior_gauge.assign_coords(lat=[25.5])
    for name,ds in [("a-grid.nc",cur),("b-measured-station.nc",gauge),("c-grid-history.nc",history),
                    ("d-measured-history.nc",prior_gauge),("e-target.nc",target)]:
        ds.to_netcdf(path/name)
    scan,_=Scanner().scan(path)
    selected={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
              for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(selected.values())},{},{})
    nodes=[dict(id="extrema",algorithm=A,parents=[selected["a-grid.nc"]],parameters={}),
           dict(id="fit",algorithm=B,parents=["extrema"],parameters={"sampling":"bilinear" if bad=="bilinear" else "nearest"})]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="fit"),resource_bindings={"target_grid":selected["e-target.nc"]}),
                              dict(id=f"remediation50-{ident}",field_workflow_protocol=protocol))
    return scan,row,gauge,expected,nh


def selective(path, target, *, check_catalogue=False, **options):
    scan,row,gauge,expected,nh=setup(path,target,**options)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    result=selected_result(scan,row)
    (_,raw),=result["files"]
    info,=result["original_report"]
    assert info["output_read_back"] and not info.get("formal_acceptance")
    assert [item["algorithm"] for item in info["executed_graph"]["nodes"]]==list(target[1:3])
    memo=next(item["outputs"]["field"]["metadata"]["report"] for item in info["trace"] if item["operation"]==target[2])
    assert memo["training_pairs"]==nh and memo["filled"]==3 and not memo["reference_used"]
    assert memo["historical_replay"]["application_labels_used_for_fitting"] is False
    assert memo["historical_replay"]["verified_modeled_extremum"]["statistic"]==target[1].removeprefix("spatial.xarray_")
    proof=next(item["outputs"]["field"]["metadata"]["field_state"] for item in info["trace"] if item["operation"]==target[1])
    assert proof["spatial_semantics"]=="cell_"+target[1].removeprefix("spatial.xarray_")
    with xr.open_dataset(BytesIO(raw)) as product:
        a=product[V].values[:,0,0].copy()
        b=gauge[V].values[:,0,0]
        np.testing.assert_array_equal(a[np.isfinite(b)],b[np.isfinite(b)])
        np.testing.assert_allclose(a[~np.isfinite(b)],expected[~np.isfinite(b)],rtol=0,atol=2e-9)
        np.testing.assert_array_equal(product.time,gauge.time)
        np.testing.assert_array_equal(product.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(product[V+"__recovered"]),[8,21,40])
        assert product[V].attrs["spatial_semantics"]=="point"
        assert product.attrs["source_role"]==product[V].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
        for attrs in (product.attrs,product[V].attrs):
            assert attrs["ecodata_resource_provenance"]=="mixed_station_observations_and_model_estimates"
            assert not {"ecodata_resource_role","ecodata_resource_for","ecodata_resource_variable","workflow_resource_role"} & attrs.keys()
    if check_catalogue:
        from shutil import copyfile
        isolated=path.with_name(path.name+"-reload")
        isolated.mkdir()
        copyfile(path/"a-grid.nc",isolated/"original-model.nc")
        (isolated/"mixed-product.nc").write_bytes(raw)
        scanned,_=Scanner().scan(isolated)
        fields={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"]==V)
                for i,r in enumerate(scanned["rows"],1)}
        protocol=make_field_workflow_protocol(scanned,{"fields":list(fields.values())},{},{})
        graph=dict(nodes=[dict(id="fit",algorithm=target[2],parents=[fields["original-model.nc"]],
                               parameters={})],output="fit")
        with pytest.raises(ValueError,match="唯一实测站点"):
            field_workflow_option(dict(graph=graph),
                dict(id="reopened-mixed-file-is-not-an-original-gauge",field_workflow_protocol=protocol))
    return a


@pytest.mark.parametrize("row",PAIRS,ids=[x[0] for x in PAIRS])
@pytest.mark.parametrize("alt",[False,True])
def test_native_desktop_actual_a_controls_only_missing_station_predictions(tmp_path,row,alt):
    result=selective(tmp_path/"base",row,alt=alt)
    changed=selective(tmp_path/"only-a",row,move=.2,alt=alt)
    separate=selective(tmp_path/"only-earlier-measured",row,obs_move=.30,alt=alt)
    assert np.flatnonzero(abs(changed-result)>1e-9).tolist()==[8]
    assert np.flatnonzero(abs(separate-result)>1e-9).tolist()==[8,21,40]
    print(json.dumps(dict(original_id=row[0],alternate=alt,A_only=float(changed[8]-result[8]),
                        B_earlier_measured_only=float(separate[8]-result[8]),NC=True)))


@pytest.mark.parametrize("row",PAIRS,ids=[x[0] for x in PAIRS])
@pytest.mark.parametrize("bad,expected",[
    ("nonmodel","extremum of original modeled cell means"),("earlier_child_missing","exact complete-cell"),
    ("wrong-clock","interval"),("reserved","Missing checked earlier"),
    ("boundary","unambiguous inside one"),("same-original","distinct original source identities"),
    ("bilinear","nearest station sampling"),("off-grid","outside"),
])
def test_refuses_forged_unsupported_or_retired_station_pairs(tmp_path,row,bad,expected):
    scan,workflow,*_=setup(tmp_path/"no",row,bad=bad)
    verify(scan,[workflow])
    assert not workflow["field_trial_passed"]
    assert expected in workflow["field_trials"][-1]["failure"]["reason"],workflow["field_trials"][-1]


@pytest.mark.parametrize("row",PAIRS,ids=[x[0] for x in PAIRS])
def test_reopened_mixed_file_never_auto_binds_as_a_new_original_gauge(tmp_path,row):
    selective(tmp_path/"mixed",row,check_catalogue=True)
