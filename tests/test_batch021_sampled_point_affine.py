"""Regression: actual sampled modeled values, not input geometry, can enter station affine."""
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify, selected_result
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.io.structures import table_dataset

A,C,B = "bridge.grid_to_points","bridge.points_to_grid","bias.station_affine"
STAMP=np.datetime64("2025-06-07T11:00:00","ns")
VAR="temperature"
X=np.arange(110.,111.001,.125);Y=np.arange(30.,31.001,.125)
TX=X[[0,2,4,6]];TY=Y[[0,2,4,6]]
P="geometry_marker"
K=1.09;C0=1.62

def true(y,x):
    return 276.8+5.1*(y-30)+3.3*(x-110)

def setup(path, *, change=0., measured_shift=0., held=200., fault=None):
    path.mkdir()
    v=true(Y[:,None],X[None,:]);v[0,0]+=change
    z=xr.Dataset({VAR:(("lat","lon"),v,dict(
       units="K",physical_variable="air_temperature",data_kind="continuous",
       spatial_semantics="grid_estimate",temporal_semantics="instantaneous" if fault!="time_mean" else "interval_mean"))},
       coords=dict(lat=Y,lon=X,time=xr.DataArray(STAMP,attrs=dict(time_basis="UTC"))),
       attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="separate-modeled-source",
                  source_role="simulation" if fault!="is_observed" else "measured"))
    coords=lambda y,x,crs="EPSG:4326": xr.Dataset({P:(("lat","lon"),np.zeros((len(y),len(x))))},
          coords=dict(lat=y,lon=x),attrs=dict(crs=crs,source_role="geometry"))
    q=coords(Y,X);t=coords(TY,TX)
    if fault=="crs_unknown":
        del q.attrs["crs"]
    if fault=="too_many_query_coordinates":
        q=coords(np.linspace(30,31,201),np.linspace(110,111,201))
    if fault=="too_many_target_coordinates":
        t=coords(np.linspace(30,31,201),np.linspace(110,111,201))
    if fault=="outside_samples":
        t=coords(np.array([29.875,30.25,30.5,30.75]),TX)
    y=[30.31,30.53,30.48,30.67];x=[110.63,110.32,110.47,110.54]
    rows=[]
    for i,(yy,xx) in enumerate(zip(y,x)):
        instant=pd.Timestamp(STAMP)+(pd.Timedelta(hours=1) if fault=="wrong_measurement_time" else pd.Timedelta(0))
        rows.append(dict(station_id=f"independent-{i}",latitude=yy,longitude=xx,unit="K",
           time=instant.isoformat()+"Z",source_role="measured",qc_flag="VALID",
           value=K*true(yy,xx)+C0+measured_shift,variable="air_temperature",split="train"))
    rows.append(dict(rows[0],station_id="do-not-use-held",value=held,split="final_test"))
    m=table_dataset(pd.DataFrame(rows),crs="EPSG:4326").assign_attrs(crs="EPSG:4326",
         ecodata_resource_role="calibration_observations",ecodata_resource_for=z.attrs["source_id"],
         ecodata_resource_provenance="measured",ecodata_resource_variable=VAR,
         source_id="independent-measured-b",source_role="measured",time_basis="UTC",temporal_semantics="instantaneous")
    for name,ds in {"a-model.nc":z,"b-survey.nc":q,"c-target.nc":t,"d-measured.nc":m}.items():
        ds.to_netcdf(path/name)
    scan,_=Scanner().scan(path)
    ids={file["name"]:next(f"D{i}.F{j}" for j,one in enumerate(file["fields"],1) if one["name"] in {VAR,P,"value"})
         for i,file in enumerate(scan["rows"],1)}
    proposal=dict(nodes=[dict(id="a",algorithm=A,parents=[ids["a-model.nc"]],parameters={"method":"linear"}),
        dict(id="c",algorithm=C,parents=["a"],parameters={"method":"linear"}),
        dict(id="b",algorithm=B,parents=["c"],parameters={})],output="b")
    task=dict(id="batch021-modeled-points-native",field_workflow_protocol=make_field_workflow_protocol(
        scan,dict(fields=list(ids.values())),{},{}))
    row=field_workflow_option(dict(graph=proposal,variable=VAR,resource_bindings={
        "sample_points":ids["b-survey.nc"],"target_grid":ids["c-target.nc"]}),task)
    return scan,row

def capture(folder,**kw):
    scan,row=setup(folder,**kw)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    p=selected_result(scan,row)
    rep=p["original_report"][0]
    assert rep["output_read_back"] and rep["quality"]=="QUALITY_ACCEPTED"
    assert [v["algorithm"] for v in rep["executed_graph"]["nodes"]]==[A,C,B]
    assert "formal_acceptance" not in rep
    with xr.open_dataset(BytesIO(p["files"][0][1])) as saved:
        assert saved.time.values==STAMP
        assert saved.attrs["source_role"]=="simulation"
        assert saved[VAR].attrs["spatial_semantics"]=="grid_estimate"
        return saved[VAR].values

def test_actual_a_model_and_independent_b_measurements_influence_curated_sampled_snapshot(tmp_path):
    original=capture(tmp_path/"original")
    np.testing.assert_allclose(original,K*true(TY[:,None],TX[None,:])+C0,rtol=0,atol=2e-9)
    modified=capture(tmp_path/"A",change=4.)
    secret=capture(tmp_path/"held",held=900.)
    calibration=capture(tmp_path/"B",measured_shift=1.31)
    out=np.zeros(original.shape);out[0,0]=K*4.
    np.testing.assert_allclose(modified-original,out,rtol=0,atol=2e-9)
    np.testing.assert_allclose(secret,original,rtol=0,atol=2e-9)
    np.testing.assert_allclose(calibration-original,1.31,rtol=0,atol=2e-9)

@pytest.mark.parametrize("fault,match",[
  ("time_mean","modeled instantaneous UTC"),
  ("is_observed","modeled instantaneous UTC"),
  ("crs_unknown","bounded finite sampled coordinates"),
  ("too_many_query_coordinates","bounded finite sampled coordinates"),
  ("too_many_target_coordinates","bounded target grid"),
  ("outside_samples","Finite single 2D background"),
  ("wrong_measurement_time","times differ"),
])
def test_sampled_affine_never_guesses_clock_role_shape_or_geometry(tmp_path,fault,match):
    scan,row=setup(tmp_path/"case",fault=fault)
    verify(scan,[row])
    assert not row["field_trial_passed"]
    assert match in row["field_trials"][-1]["failure"]["reason"],row["field_trials"]
