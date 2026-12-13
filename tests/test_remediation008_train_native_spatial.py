"""Projected values need a genuine grid; an areal footprint is not a center estimate."""
from contextlib import ExitStack
from io import BytesIO
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from test_remediation50_cycle001_spatial import (
    REG,actual,field,context,put,op,netcdf,COARSE,QUERY,attrs,areal,target,VAR,
)
from test_remediation50_cycle002_spatial import particulate
from test_remediation50_cycle004_spatial import timed_particulate
from test_noncount_live_nonnegative_area_partitions import assign_calendar_day_fixture
from test_remediation50_cycle005_spatial import identity_target
from test_batch021_history_output_directions import graph
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop import field_workflows
from ecodata.desktop.scan import Scanner
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.workflow_inputs import _native_exact_spatial_snapshot
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

MIN="spatial.xarray_min";MED="spatial.xarray_median";CUB="spatial.xarray_cubic"
SERIES="constraint.series_nonnegative";CLIP="raster_task.nonnegative"
NEAR="spatial.regrid.nearest";AREA="spatial.conservative";PM="pm25"
PAIR={"08-098":(MED,CUB,VAR),"09-010":(CLIP,AREA,PM),
      "09-028":(SERIES,NEAR,PM),"09-029":(SERIES,MIN,PM)}

def variant_data(i,k):
    if i=="08-098":
        raw=attrs(areal("cell_mean"))
        if k:
            raw=raw.assign_coords(time=raw.time+np.timedelta64(17,"h"))
            raw["time_bounds"]+=np.timedelta64(17,"h")
            raw.time.attrs.update(timezone="UTC",bounds="time_bounds")
            raw[VAR].values[:]+=.35*np.cos(np.indices(raw[VAR].shape)[0]*.675)
        g=target(COARSE).assign_attrs(source_id="distinct original median tile geometry")
        qaxes=tuple(tuple(np.array(c)+(0.018 if k else 0)) for c in QUERY)
        g2=target(qaxes).assign_attrs(source_id="distinct surveyed downstream cubic centers")
        raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="hours since 2024-02-29"
        return raw,g,g2,context(raw,COARSE,parameters={"target_grid":g,"cubic_target_grid":g2})
    if i=="09-010":
        raw=particulate().copy(deep=True)
        raw[PM].attrs.update(spatial_semantics="cell_mean")
        raw.attrs.update(spatial_semantics="cell_mean")
        if k:
            raw=raw.assign_coords(time=raw.time+np.timedelta64(15,"h"))
            raw["time_bounds"]+=np.timedelta64(15,"h")
            raw.time.attrs.update(timezone="UTC",bounds="time_bounds")
            raw[PM].values[:]+=.41+.13*np.sin(np.indices(raw[PM].shape)[1])
        g=identity_target(COARSE,"independently surveyed same true areas")
        for axis in ("lat","lon"):
            native=raw[raw[axis].attrs["bounds"]].transpose(axis,...).values
            name=axis+"_bounds"
            g[name]=((axis,"bounds"),np.column_stack((native[::2,0],native[1::2,1])))
            g[axis].attrs["bounds"]=name
        raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="hours since 2024-02-29"
        return raw,g,None,context(raw,COARSE,var=PM,unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":g})
    raw=assign_calendar_day_fixture(timed_particulate("grid_estimate"),days=21)
    if k:
        raw.coords["time"]=raw.time+np.timedelta64(41,"D")
        raw["time_bounds"]+=np.timedelta64(41,"D")
        raw.time.attrs.update(timezone="UTC",bounds="time_bounds")
        raw[PM].values[:]+=.31*np.sin(np.indices(raw[PM].shape)[1]*.54)
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="days since 2024-01-01"
    qaxes=COARSE if i=="09-029" else tuple(tuple(np.array(c)+(0.019+.009*k)) for c in COARSE)
    g=identity_target(qaxes,"distinct native grid query targets")
    return raw,g,None,context(raw,qaxes,var=PM,unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":g})

def ctl(i):
    a,b,v=PAIR[i]
    return op("A",a),op("B",b,"A"),v

@pytest.mark.parametrize("i",PAIR)
@pytest.mark.parametrize("k",[0,1])
def test_actual_two_geometries_and_nonuniform_A_influence(i,k):
    a,b,v=ctl(i);raw,g,g2,c=variant_data(i,k)
    answer=actual(c,a,b)
    out=answer.data.dataset
    source=raw[v].values
    if i=="08-098":
        p=field(c,a)
        expected=np.median(source.reshape(4,2,4,2),axis=(1,3))
        np.testing.assert_allclose(p[v],expected,atol=1e-10)
        target_y,target_x=np.meshgrid(g2.lat.values,g2.lon.values,indexing="ij")
        expected=RegularGridInterpolator((p.lat.values,p.lon.values),expected,method="cubic")((target_y,target_x))
        np.testing.assert_allclose(out[v],expected,atol=1e-8)
        assert out[v].attrs["spatial_semantics"]=="grid_estimate"
        assert out[v].attrs["spatial_statistic"]=="interpolated_median"
        assert out[v].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        assert not REG.get("spatial.regrid.conservative").compatibility(put(c,out)).eligible
    elif i=="09-010":
        area=np.diff(np.sin(np.deg2rad(raw.lat_bounds.values)),axis=1)
        weights=np.broadcast_to(area,raw[v].shape)
        oracle=(np.maximum(raw[v].values,0)*weights).reshape(4,2,4,2).sum((1,3))/weights.reshape(4,2,4,2).sum((1,3))
        np.testing.assert_allclose(out[v],oracle,rtol=0,atol=1e-9)
        for n in ("lat_bounds","lon_bounds"):
            np.testing.assert_array_equal(out[n],g[n])
        assert out[v].attrs["spatial_semantics"]=="cell_mean" and (out[v]>=0).all()
    elif i=="09-028":
        rows=np.argmin(abs(raw.lat.values[:,None]-g.lat.values[None,:]),axis=0)
        cols=np.argmin(abs(raw.lon.values[:,None]-g.lon.values[None,:]),axis=0)
        expected=np.maximum(0,source)[:,rows[:,None],cols[None,:]]
        np.testing.assert_allclose(out[v],expected,rtol=0,atol=1e-10)
        assert out[v].attrs["spatial_semantics"]=="grid_estimate"
    else:
        oracle=np.minimum.reduce(np.maximum(source,0).reshape(len(raw.time),4,2,4,2),axis=(2,4))
        np.testing.assert_allclose(out[v],oracle,rtol=0,atol=1e-10)
        assert out[v].attrs["spatial_semantics"]=="grid_estimate"
        assert out[v].attrs["spatial_statistic"]=="sample_min"
        assert out[v].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        assert not REG.get("spatial.regrid.conservative").compatibility(put(c,out)).eligible
    changed=raw.copy(deep=True)
    changed[v].values[...,0:4,0:4]+=2.9
    w=field(put(c,changed),a,b)
    effects=float(abs(w[v]-out[v]).max());assert effects>.25
    np.testing.assert_array_equal(raw.time,out.time)
    np.testing.assert_array_equal(raw.time_bounds,out.time_bounds)
    netcdf(out,v)
    if i=="09-010":
        file,_=artifact(out,"explicit-real-area-projected.nc",v)
        with xr.open_dataset(BytesIO(file[1])) as reopen:
            for k_ in ("lat_bounds","lon_bounds"):np.testing.assert_array_equal(reopen[k_],g[k_])
    print(json.dumps(dict(case=i,variant=k,A_effect=effects,readback=True,ordinary=False,
        numerical_targets=out[v].size,expected_spatial_semantics=out[v].attrs["spatial_semantics"])))

@pytest.mark.parametrize("i,fault,why",[
    ("08-098","short","four source samples"),("08-098","outside","extrapolate|outside|nonfinite"),
    ("09-010","point","cell_mean|cell mean|areal"),("09-010","shrink","footprint|bounds|complete"),
    ("09-010","clock","UTC|timestamp|clock"),("09-010","protected","protected|evaluation"),
    ("09-010","conflicting_provenance","original modeled"),
    ("09-028","1d","rectilinear|lat and lon|lat.*lon"),("09-029","1d","two-dimensional"),
    ("09-028","sign","nonnegative timed"),("09-029","sign","nonnegative timed"),
])
def test_shape_clock_projection_and_area_cannot_be_fabricated(i,fault,why):
    a,b,v=ctl(i);raw,g,q,c=variant_data(i,0)
    if fault=="short":
        g=g.isel(lat=slice(1,None),lon=slice(1,None))
        interior=tuple(tuple(np.linspace(float(g[d].min())+.07,float(g[d].max())-.07,4)) for d in ("lat","lon"))
        c=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
                  parameters={**c.parameters,"target_grid":g,"cubic_target_grid":target(interior)})
    if fault=="outside":
        bad=q.assign_coords(lat=[float(g.lat.min())-.07,*q.lat.values[1:]])
        c=replace(c,parameters={**c.parameters,"cubic_target_grid":bad})
    if fault=="point":raw[v].attrs["spatial_semantics"]="grid_estimate"
    if fault=="shrink":g.lat_bounds.values[0,0]+=.011
    if fault=="clock":
        raw.time.attrs["timezone"]="America/Denver";raw.attrs.pop("time_basis",None)
    if fault=="protected":raw.attrs["split"]="holdout"
    if fault=="conflicting_provenance":raw[v].attrs["ecodata_resource_provenance"]="measured"
    if fault=="1d":raw=raw.isel(lat=1,lon=1)
    if fault=="sign":c=replace(c,model_constraints=dict(unit="ug/m3"))
    with pytest.raises(ValueError,match=why):
        actual(put(c,raw),a,b)


@pytest.mark.parametrize("i",PAIR)
def test_ordinary_auto_scans_requested_stage_geometries(tmp_path,i):
    a,b,v=ctl(i);raw,g,g2,c=variant_data(i,1)
    def declared(d,role,name):
        return d.assign({name:(("lat","lon"),np.ones((len(d.lat),len(d.lon))),{"units":"1"})}).assign_attrs(
            ecodata_resource_role=role,ecodata_resource_provenance="geometry",
            ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=v)
    files={"native.nc":(raw,v),"stage.nc":(declared(g,"target_grid","stage_geometry"),"stage_geometry")}
    if g2 is not None:
        files["end.nc"]=(declared(g2,"cubic_target_grid","end_geometry"),"end_geometry")
    for key,(d,name) in files.items():d.to_netcdf(tmp_path/key)
    scan,_=Scanner().scan(tmp_path);ids,review={},{}
    for j,r in enumerate(scan["rows"],1):
        name=files[r["name"]][1]
        k,f=next((k,f) for k,f in enumerate(r["fields"],1) if f["name"]==name)
        ids[r["name"]]=code=f"D{j}.F{k}";review[code]=dict(variable_name=name,header=f.get("original_header",name))
    proto=make_field_workflow_protocol(scan,{"fields":[ids[key] for key in files]},{"target_unit":raw[v].attrs["units"]},review)
    gph=graph(a,b);gph["nodes"][0]["parents"]=[ids["native.nc"]]
    row=field_workflow_option(dict(graph=gph),dict(field_workflow_protocol=proto,id="cycle008-native-precise"))
    expected_roles={"target_grid":ids["stage.nc"]}
    if g2 is not None:expected_roles["cubic_target_grid"]=ids["end.nc"]
    assert row["resource_bindings"]==expected_roles
    assert len(row["automatic_connections"])==len(expected_roles)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    final=field_workflows.selected_result(scan,row)
    expected=field(c,a,b)
    with xr.open_dataset(BytesIO(final["files"][0][1])) as nc:
        np.testing.assert_allclose(nc[v],expected[v],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(nc.time_bounds,expected.time_bounds)
        if i=="09-010":
            for n in ("lat_bounds","lon_bounds"):np.testing.assert_array_equal(nc[n],g[n])
    clock=scan.get("_workflow_sample_locks",{}).get((row["task"],v))
    if raw[v].ndim==3:
        assert clock and len(clock.days)>=5 and set(clock.days).isdisjoint(*scan["_workflow_development_days"].values())
    print(json.dumps(dict(case=i,desktop_auto_geometry=True,readback=True,true_bound_roles=len(expected_roles),
                         locked_days=len(clock.days) if clock else None,projected_quantity=raw[v].attrs["physical_variable"])))


@pytest.mark.parametrize("i",["08-098","09-010"])
@pytest.mark.parametrize("fault",["held_file","spatially_split","misidentified_as_measured","oversized_ancillary"])
def test_desktop_native_snapshot_is_not_an_evaluation_or_label_reader(tmp_path,i,fault):
    raw,_,_,_=variant_data(i,0)
    _,_,name=PAIR[i]
    if fault=="held_file":
        raw.attrs["split"]="holdout"
    if fault=="spatially_split":
        raw["split"]=("lat",["development"]*7+["holdout"])
    if fault=="misidentified_as_measured":
        raw[name].attrs["ecodata_resource_provenance"]="measured"
    if fault=="oversized_ancillary":
        raw["extraneous_data"]=("unrelated",np.zeros(250_001,dtype="int8"))
        raw[name].attrs["ancillary_variables"]="extraneous_data"
    raw.to_netcdf(tmp_path/"native.nc")
    scan,_=Scanner().scan(tmp_path)
    row,=scan["rows"]
    field,=tuple(f for f in row["fields"] if f["name"]==name)
    with ExitStack() as stack, pytest.raises(ValueError,match="unprotected|protected spatial|ancillary data budget"):
        _native_exact_spatial_snapshot(row,field,stack)
