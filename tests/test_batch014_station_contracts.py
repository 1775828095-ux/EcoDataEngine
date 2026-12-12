"""Actual desktop evidence for bounded warped-station calibration and checked model aggregation."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Transformer
from rasterio.warp import calculate_default_transform

from ecodata.desktop.field_workflows import execute, selected_result, verify, TRIAL_ERRORS
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.io.structures import table_dataset
from test_workflow_station_grid_pairs import _write, _out


def _proposal(tmp_path, steps, product, *, target=None):
    scan,_=Scanner().scan(tmp_path)
    fields={row["name"]:next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1)
                           if f["name"] in {product,"geometry","value"})
            for i,row in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(fields.values())},{},{})
    nodes=[dict(id=key,algorithm=op,parents=[fields.get(p,p) for p in parents],parameters=params)
           for key,op,parents,params in steps]
    entry=dict(graph=dict(nodes=nodes,output=nodes[-1]["id"]),variable=product)
    if target:
        entry["resource_bindings"]={"target_grid":fields[target]}
    return scan,field_workflow_option(entry,dict(id="batch014-contract-check",field_workflow_protocol=protocol))


@pytest.mark.parametrize("upstream,downstream,support",[
    ("spatial.xarray_mean","fusion.station_grid_monthly_ratio","grid_estimate"),
    ("spatial.conservative","fusion.station_grid_ratio","cell_mean"),
])
@pytest.mark.parametrize("fault",[None,"wrong-area-declaration"])
def test_station_aggregation_requires_distinct_honest_source_support(tmp_path,upstream,downstream,support,fault):
    n,nh=40,366
    left=_write(tmp_path,"a-model.nc","known-model","2002-01-30",n,right=True)
    prior=_write(tmp_path,"c-history.nc","known-model","2000-01-01",nh,right=True,
                 role="historical_simulation",link="known-model")
    gauge=_write(tmp_path,"b-gauge.nc","independent-gauge","2002-01-30",n,right=True,station=True,
                 role="observations",link="known-model",station_id="independent-gauge",holes=(2,23,35))
    old=_write(tmp_path,"d-earlier-gauge.nc","independent-gauge","2000-01-01",nh,right=True,station=True,
               role="training_reference",link="independent-gauge",station_id="independent-gauge",factor=1.62)
    def bound(ds,d):
        for axis in ("lat","lon"):
            k=axis+"_bounds"; c=ds[axis].values
            ds[k]=((axis,"edges"),np.column_stack((c-d/2,c+d/2)))
            ds[axis].attrs["bounds"]=k
        return ds
    def widen(ds):
        a=ds.precip
        z=ds.drop_dims(["lat","lon"]).assign_coords(lat=[24.75,25.25,25.75,26.25],
                                                    lon=[-108.25,-107.75,-107.25,-106.75])
        declared=({"grid_estimate":"cell_mean","cell_mean":"grid_estimate"}[support] if fault else support)
        z["precip"]=(("time","lat","lon"),np.broadcast_to(a.values[:,0,0,None,None],(len(a.time),4,4)).copy(),
                     dict(a.attrs,spatial_semantics=declared))
        return bound(z.assign_attrs(source_role="simulation"),.5)
    g=bound(xr.Dataset({"geometry":(("lat","lon"),np.zeros((2,2)))},
               coords=dict(lat=[25.,26.],lon=[-108.,-107.]),attrs=dict(crs="EPSG:4326")),1.)
    site={"lat":[25.62],"lon":[-107.4]}
    for name,ds in (("a-model.nc",widen(left)),("b-gauge.nc",gauge.assign_coords(**site)),
                    ("c-history.nc",widen(prior)),("d-earlier-gauge.nc",old.assign_coords(**site)),("e-target.nc",g)):
        ds.to_netcdf(tmp_path/name)
    scan,row=_proposal(tmp_path,[("a",upstream,["a-model.nc"],{}),("b",downstream,["a"],{"sampling":"nearest"})],
                       "precip",target="e-target.nc")
    if fault:
        verify(scan,[row])
        assert not row["field_trial_passed"]
        error=row["field_trials"][-1]["failure"]["reason"]
        expected=("original model centre",) if support=="grid_estimate" else ("declared area means","cell_mean or flux")
        assert any(label in error for label in expected)
        return
    ds,rep=_out(scan,row,verified=True)
    gauge_true=gauge.precip.values[:,0,0]; keep=np.isfinite(gauge_true)
    y=ds.precip.values[:,0,0]
    np.testing.assert_array_equal(y[keep],gauge_true[keep])
    np.testing.assert_allclose(y[~keep],(left.precip.values[:,1,1]*1.62)[~keep])
    np.testing.assert_array_equal(ds.time_bounds,gauge.time_bounds)
    proof=next(t["outputs"]["field"]["metadata"]["report"] for t in rep["trace"] if t["operation"]==downstream)
    assert proof["training_pairs"]==366 and proof["historical_replay"]["operations"]==[upstream]


@pytest.mark.parametrize("support",["instantaneous","interval_mean","clock_missing"])
def test_warp_to_station_affine_uses_true_instant_snapshot_and_independent_calibration(tmp_path,support):
    time=np.datetime64("2024-08-15T12:00","ns")
    to_metric=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True)
    x0,y0=to_metric.transform(109.7,.27)
    delta=2200.
    x=x0+np.arange(5)*delta;y=y0+np.arange(5)*delta
    u,v=np.mgrid[:5,:5]; field=281. + .37*u + .73*v
    temporal="mean" if support=="interval_mean" else "instantaneous"
    dataset=xr.Dataset({"temperature":(("y","x"),field,dict(spatial_semantics="grid_estimate",
                                          temporal_semantics=temporal,units="K",physical_variable="air_temperature",
                                          data_kind="continuous"))},
                        coords=dict(y=y,x=x,time=time),attrs=dict(crs="EPSG:3857",source_role="simulation",
                        source_id="native-metric-model"))
    if support!="clock_missing":
        dataset.attrs["time_basis"]="UTC"
    dataset.to_netcdf(tmp_path/"background.nc")
    transform,w,h=calculate_default_transform("EPSG:3857","EPSG:4326",5,5,x[0]-delta/2,y[0]-delta/2,
                                               x[-1]+delta/2,y[-1]+delta/2)
    lat=(transform.f+(np.arange(h)+.5)*transform.e)[::-1];lon=transform.c+(np.arange(w)+.5)*transform.a
    rx,ry=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True).transform(*np.meshgrid(lon,lat))
    i=np.floor((ry-y[0]+delta/2)/delta).astype(int);j=np.floor((rx-x[0]+delta/2)/delta).astype(int)
    predicted=field[i,j]
    locations=[(1,1),(1,3),(3,1),(3,3)]
    frame=pd.DataFrame(dict(station_id=list("abcd"),time=[str(time)+"Z"]*4,
        latitude=[lat[a] for a,_ in locations],longitude=[lon[b] for _,b in locations],variable=["air_temperature"]*4,
        value=[1.28*predicted[a,b]+2. for a,b in locations],unit=["K"]*4,qc_flag=["VALID"]*4,split=["train"]*4))
    ds=table_dataset(frame,crs="EPSG:4326").assign_attrs(crs="EPSG:4326",source_role="measured",
        time_basis="UTC",temporal_semantics="instantaneous",ecodata_resource_role="calibration_observations",
        ecodata_resource_for="native-metric-model",ecodata_resource_variable="temperature",ecodata_resource_provenance="measured")
    ds.to_netcdf(tmp_path/"independent-calibration.nc")
    steps=[("warp","bridge.reproject_crs",["background.nc"],dict(target_crs="EPSG:4326",resampling="nearest")),
           ("cal","bias.station_affine",["warp"],{})]
    scan,row=_proposal(tmp_path,steps,"temperature")
    verify(scan,[row])
    if support!="instantaneous":
        assert not row["field_trial_passed"]
        reason=row["field_trials"][-1]["failure"]["reason"]
        assert "explicit UTC instantaneous background" in reason or (support=="clock_missing" and "时间坐标" in reason)
        with pytest.raises(TRIAL_ERRORS,match="explicit UTC instantaneous background"):
            execute(scan,row,full=True)
        return
    assert row["field_trial_passed"]
    result=selected_result(scan,row)
    (report,)=result["original_report"]
    (_,payload),=result["files"]
    with xr.open_dataset(BytesIO(payload)) as ds:
        assert ds.time.values==time and ds.attrs["crs"]=="EPSG:4326"
        np.testing.assert_allclose(ds.temperature,1.28*predicted+2.)
    proof=next(z["outputs"]["field"]["metadata"]["report"] for z in report["trace"] if z["operation"]=="bias.station_affine")
    assert proof["scoped_calibration_observations"] and proof["training_count"]==4 and not proof["reference_used"]
