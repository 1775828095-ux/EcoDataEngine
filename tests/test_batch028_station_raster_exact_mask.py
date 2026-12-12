"""Actual exact nearest subset cannot strip the measured/estimated distinction."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.raster_temporal import _exact_bounded_nearest
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch026_station_grid_gap_nearest import APP, OLD, V, daily

A="fusion.station_grid_ratio"
B="temporal.raster_nearest"


def actual_select(tmp_path, move=0.):
    tmp_path.mkdir()
    n=len(APP)
    g=np.ones((n,7,7))*5.+np.arange(n)[:,None,None]%11
    g[8,3,3]+=move
    older=np.ones((len(OLD),7,7))*4.+np.arange(len(OLD))[:,None,None]%11
    gauge=(15.+np.arange(n)%8)[:,None,None]
    gauge[[8,31]]=np.nan
    give=[0,8,31,59]
    ds=[daily(APP,g),daily(APP,gauge,site=True,role="observations"),
        daily(OLD,older,role="historical_simulation"),
        daily(OLD,(older[:,3:4,3:4]*1.8),site=True,role="training_reference"),
        xr.Dataset({"day_number":("time",give,{"units":"1"})},coords={"time":APP[give]+np.timedelta64(1,"D")},
             attrs={"time_basis":"UTC","source_role":"target_geometry"})]
    for i,x in enumerate(ds):x.to_netcdf(tmp_path/f"{i:02}.nc")
    scan,_=Scanner().scan(tmp_path)
    ids=[next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"] in {V,"day_number"})
         for i,row in enumerate(scan["rows"],1)]
    p=make_field_workflow_protocol(scan,{"fields":ids},{},{})
    nodes=[dict(id="fuse",algorithm=A,parents=[ids[0]],parameters={}),
           dict(id="pick",algorithm=B,parents=["fuse"],parameters={})]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="pick"),variable=V,
                   resource_bindings={"target_time":ids[4]}),dict(id="timed-rain-keep-mask",field_workflow_protocol=p))
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    result=selected_result(scan,row)
    r,=result["original_report"]
    checks=next(z["outputs"]["field"]["metadata"]["report"] for z in r["trace"] if z["operation"]==B)
    assert not checks["temporal_interpolation_executed"] and checks["selected_labels"]==4
    with xr.open_dataset(BytesIO(result["files"][0][1])) as out:
        name=out[V].attrs["recovery_mask"]
        np.testing.assert_array_equal(out[name].values[:,0,0],[0,1,1,0])
        np.testing.assert_array_equal(out.time_bounds,ds[1].time_bounds.isel(time=give))
        a=out[V].values[:,0,0].copy()
        np.testing.assert_allclose(a,[15.,g[8,3,3]*1.8,g[31,3,3]*1.8,gauge[59,0,0]])
    return a


def test_actual_desktop_selects_four_bounded_station_days_and_recovery_mask(tmp_path):
    a=actual_select(tmp_path/"base")
    b=actual_select(tmp_path/"A-only",move=4.)
    np.testing.assert_allclose(b-a,[0.,7.2,0.,0.],rtol=0,atol=1e-9)


@pytest.mark.parametrize("case,reason",[("missing","cannot lose declared"),("bad","binary recovery mask"),("shift","cannot move an interval")])
def test_nearest_refuses_broken_provenance_or_different_interval(case,reason):
    ds=daily(APP,np.ones((len(APP),1,1)),site=True)
    mark=V+"__recovered"
    ds[V].attrs["recovery_mask"]=mark
    d=ds.time.values[[3,8]]
    if case in {"bad","shift"}:ds[mark]=xr.ones_like(ds[V],dtype="uint8")
    if case=="bad":ds[mark].values[3,0,0]=2
    if case=="shift":d=d+np.timedelta64(12,"h")
    with pytest.raises(ValueError,match=reason):
        _exact_bounded_nearest(ds,V,d,checked_station_recovery=True)
