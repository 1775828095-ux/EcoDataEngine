"""Use distinct approved centre grids and actual Ordinary Kriging, never station claims."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pykrige.ok import OrdinaryKriging
from pyproj import CRS, Transformer

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,geometry,shape

B="raster_task.station.pykrige_ordinary"
MIN="spatial.xarray_min"
MAX="spatial.xarray_max"
BIL="spatial.bilinear"
RASTER_BIL="raster_task.spatial.bilinear"
NEAR="spatial.regrid.nearest"
CUB="spatial.xarray_cubic"
RASTER_CUB="raster_task.spatial.xarray_cubic"
METHODS=(RASTER_BIL,RASTER_CUB,MIN,BIL,MAX,NEAR,CUB)


def fixture(method,phase=0):
    # Both exact test coordinates are independent of the B station wrapper.
    # The eligible numeric field is a forecast, not station-height or area truth.
    raw,mid,goal=shape("spatial.xarray_mean" if method in {MIN,MAX} else "spatial.regrid.nearest",phase)
    y,x=np.indices(raw[VAR].shape)
    raw[VAR].values[:]+=.07*np.sin((y+phase*.79)*1.11)*np.cos(x*.53)
    if phase:
        goal=geometry(goal.lat.values+.0042,goal.lon.values-.0056,"second approved final centres",raw.time.values)
    return raw,mid,goal


def base(raw,mid,goal,method,*,scoped=True):
    params={"target_grid":goal,"centre_intermediate_target_grid":mid} if scoped else {"target_grid":mid}
    opts={}
    return (AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(goal.lat.values),tuple(goal.lon.values),
              parameters=params,model_constraints={"unit":"K"}),
            ("A",method,["source:0"],opts),("B",B,["A"],{}))


def kriging(prior,goal):
    yy,xx=np.meshgrid(prior.lat.values,prior.lon.values,indexing="ij")
    y,x=np.meshgrid(goal.lat.values,goal.lon.values,indexing="ij")
    crs=CRS.from_proj4(f"+proj=aeqd +lat_0={y.mean()} +lon_0={x.mean()} +datum=WGS84 +units=m")
    tf=Transformer.from_crs("EPSG:4326",crs,always_xy=True)
    px,py=tf.transform(xx.ravel(),yy.ravel())
    qx,qy=tf.transform(x.ravel(),y.ravel())
    method=OrdinaryKriging(px,py,prior[VAR].values.ravel(),variogram_model="linear",pseudo_inv=True)
    p,_=method.execute("points",qx,qy)
    return np.asarray(p).reshape(y.shape)


def verify(method,phase,*,scoped=True):
    raw,mid,goal=fixture(method,phase)
    c,a,b=base(raw,mid,goal,method,scoped=scoped)
    qa=replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),parameters={"target_grid":mid})
    prior=run(qa,graph(a)).data.dataset
    assert prior[VAR].dims==("lat","lon")
    if method in {MIN,MAX}:
        q=raw[VAR].values.reshape(4,2,4,2)
        expect=q.min((1,3)) if method==MIN else q.max((1,3))
        np.testing.assert_allclose(prior[VAR],expect,atol=1e-10,rtol=0)
    result=run(c,graph(a,b))
    d=result.data.dataset
    metadata=backend_report(result,B)
    assert metadata["boundary_extended_pixels"]==0 and metadata["upstream"]=="station.pykrige_ordinary"
    assert d.time.values==raw.time.values
    np.testing.assert_array_equal(d.lat,goal.lat)
    np.testing.assert_array_equal(d.lon,goal.lon)
    truth=kriging(prior,goal)
    np.testing.assert_allclose(d[VAR],truth,atol=1e-9,rtol=0)
    moved=raw.copy(deep=True)
    moved[VAR].values[2:6,2:6]+=1.27
    p=run(replace(c,sources=(EcoDataBundle(moved),)),graph(a,b)).data.dataset
    delta=float(abs(d[VAR]-p[VAR]).max())
    assert delta>.31
    assert "kriging_variance" not in d
    netcdf(d,VAR)
    if scoped:
        assert metadata["used_distinct_actual_intermediate_ordinary_values"] is True
        assert d[VAR].attrs["source_role"]=="model_estimate"
        assert d[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    print("STATION50V2 "+json.dumps(dict(method=method,case=phase,A_only=delta,NC=True,units="K",
        clock=str(d.time.values),source_shape=list(prior[VAR].shape),target_shape=list(d[VAR].shape),
        oracle_error=float(abs(d[VAR].values-truth).max()),scoped=scoped)))
    return d


@pytest.mark.parametrize("method",METHODS)
@pytest.mark.parametrize("phase",[0,1])
def test_two_actual_native_centre_controls(method,phase):
    verify(method,phase)


@pytest.mark.parametrize("bad,problem",[("same","strictly inside|same|distinct"),("outside","strictly inside"),
  ("utc","different verified UTC"),("held","geometry-only"),("many-times","single labelled raster time"),
  ("false-field","geometry-only"),("ordinary-work-size","bounded"),("detached","exact live spatial producer"),
  ("uncertainty","no measured observations"),("bounds","finite actual model values"),("conflict","conflicts with")])
def test_ordinary_centre_route_hard_guards(bad,problem):
    raw,mid,goal=fixture(RASTER_CUB)
    if bad=="same":goal=geometry(mid.lat.values,mid.lon.values,"intent with same coords",raw.time.values)
    if bad=="outside":goal=goal.assign_coords(lat=goal.lat.values+.19)
    if bad=="utc":
        goal=goal.assign_coords(time=goal.time.values+np.timedelta64(16,"m"))
        goal.time.attrs["time_basis"]="UTC"
    if bad=="held":mid=mid.assign_attrs(source_role="holdout")
    if bad=="many-times":raw=raw.expand_dims("time");raw=raw.reindex(time=[raw.time.values[0],raw.time.values[0]+np.timedelta64(1,"h")],method="nearest")
    if bad=="false-field":goal=goal.assign(fake=(("lat","lon"),np.ones((goal.sizes["lat"],goal.sizes["lon"]))))
    if bad=="ordinary-work-size":
        mid=geometry(np.linspace(float(mid.lat.min()),float(mid.lat.max()),33),
                     np.linspace(float(mid.lon.min()),float(mid.lon.max()),31),"excessive RBF proxy sites")
    if bad=="bounds":raw.time.attrs["bounds"]="time_bounds"
    c,a,b=base(raw,mid,goal,RASTER_CUB)
    if bad=="uncertainty":c=replace(c,parameters={**c.parameters,"require_uncertainty":True})
    if bad=="conflict":c=replace(c,parameters={**c.parameters,"raster_cubic_target_grid":goal})
    if bad=="detached":
        with pytest.raises(SchemaError,match=problem):run(c,graph(("B",B,["source:0"],{})))
    else:
        with pytest.raises(ValueError,match=problem):run(c,graph(a,b))

@pytest.mark.parametrize("method",METHODS)
def test_native_ordinary_automatically_binds_two_approved_geometries_in_desktop(method,tmp_path):
    from contextlib import ExitStack
    from copy import deepcopy
    from io import BytesIO

    import xarray as xr
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    raw,mid,goal=fixture(method)
    latent=raw
    # Freeze a contiguous 8×8 development region; the two later rows and
    # columns ensure the scanner's reserved outer area is not used.
    for axis in ("lat","lon"):
        old=latent[axis].values
        dx=old[-1]-old[-2]
        latent=latent.reindex({axis:np.r_[old,old[-1]+dx,old[-1]+2*dx]},method="nearest")
    role="centre_intermediate_target_grid"
    found=[]
    for label in ("reference","A-only","inert-footprint-payload"):
        k=tmp_path/label
        k.mkdir()
        d=latent.copy(deep=True)
        if label=="A-only":d[VAR].values[2:6,2:6]+=1.27
        d.to_netcdf(k/"initial.nc")
        for key,r in ((role,mid),("target_grid",goal)):
            z=r.copy(deep=True).assign_attrs(ecodata_resource_role=key,ecodata_resource_provenance="geometry",
                 ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            z["footprint"]=(("lat","lon"),np.full((z.sizes["lat"],z.sizes["lon"]),4.4 if label=="inert-footprint-payload" else 1.),
                            dict(units="1"))
            z.to_netcdf(k/(key+".nc"))
        scan,_=Scanner().scan(k)
        ids={};known={}
        for i,row in enumerate(scan["rows"],1):
            field=VAR if row["name"]=="initial.nc" else "footprint"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==field:
                    fid=f"D{i}.F{j}"
                    ids[row["name"]]=fid
                    known[fid]={"variable_name":field}
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["initial.nc"]]},{"target_unit":"K"},known)
        include_training_resources(scan,protocol,known)
        g=graph(("A",method,[ids["initial.nc"]],{}),("B",B,["A"],{}))
        row=field_workflow_option({"graph":g},{"id":"ordinary-distinct-centres","field_workflow_protocol":protocol})
        assert row["resource_bindings"]=={role:ids[role+".nc"],"target_grid":ids["target_grid.nc"]}
        assert {e["role"] for e in row["automatic_connections"]}=={role,"target_grid"}
        if label=="reference":
            dup=deepcopy(protocol)
            other=deepcopy(next(p for p in dup["sources"] if p.get("resource_role")==role))
            other.update(id=f"source:{len(dup['sources'])}",field_id="D99.F1",member_token="other-possible-geometry")
            dup["sources"].append(other);dup["source_count"]+=1
            with pytest.raises(ValueError,match="unique checked geometry"):
                field_workflow_option({"graph":g},{"id":"ambiguous","field_workflow_protocol":dup})
        if label=="reference":
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.desktop.workflow_inputs import bind_workflow_inputs

            with ExitStack() as stack,pytest.raises(ValueError,match="protected evaluation"):
                bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,resources=row["resource_bindings"],
                    registry=platform_registry(),sample_phase="acceptance",variable=VAR)
        verify(scan,[row])
        assert row["field_trial_passed"],row["field_trials"]
        pick=selected_result(scan,row)
        original,=pick["original_report"]
        assert original["output_read_back"] and [n["algorithm"] for n in original["executed_graph"]["nodes"]]==[method,B]
        with xr.open_dataset(BytesIO(pick["files"][0][1])) as got:
            assert got[VAR].attrs["source_role"]=="model_estimate"
            np.testing.assert_array_equal(got.lat,goal.lat)
            np.testing.assert_array_equal(got.lon,goal.lon)
            np.testing.assert_array_equal(got.time,raw.time)
            found.append(got[VAR].values.copy())
    np.testing.assert_array_equal(found[0],found[2])
    delta=float(abs(found[1]-found[0]).max())
    assert delta>.31
    print("STATION50V2-DESKTOP "+json.dumps(dict(method=method,desktop=True,A_only=delta,NC=True,
          automatic_checked_geometry_resources=2,declared_cover_values_inert=True,DeepSeek=False,formal_acceptance=False)))
