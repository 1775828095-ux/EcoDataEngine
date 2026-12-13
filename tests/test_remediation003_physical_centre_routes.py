"""Exact weighted, IDW, bilinear and true area centre paths."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.raster_reconstruction_task import edges,grid_edges,overlap_weights
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,geometry,ref_linear,shape
from test_remediation002_ordinary_centre_routes import kriging

PRIMARY="fusion.primary_weighted_mean"
IDW="raster_task.fusion.idw"
AREA="spatial.regrid.conservative"
BIL="raster_task.spatial.bilinear"
ORDINARY="raster_task.station.pykrige_ordinary"
LINEAR="raster_task.station.metpy_linear"


def bins(ds):
    for a in ("lat","lon"):
        v=edges(ds[a])
        ds[a+"_bounds"]=((a,"bnd"),np.column_stack([v[:-1],v[1:]]))
        ds[a].attrs["bounds"]=a+"_bounds"
    return ds


def fixture(a,variant=0,*,checked=True):
    d,mid,target=shape("spatial.xarray_mean" if a==AREA else "spatial.regrid.nearest",variant)
    y,x=np.indices(d[VAR].shape)
    d[VAR].values[:]+=.093*np.cos(.71*x+.34*y+variant)
    if a==AREA:
        d=bins(d)
        d[VAR].attrs.update(spatial_semantics="cell_mean",cell_methods="area: mean")
        mid=bins(mid)
    if variant:
        target=geometry(target.lat.values+.0028,target.lon.values-.0053,
                        "different checked UTC run geometry",d.time.values)
    pair=(EcoDataBundle(d),)
    options={}
    if a==PRIMARY:
        second=d.copy(deep=True).assign_attrs(source_id="separate independently estimated model")
        second[VAR].values[:]+=.37+.013*y*x
        pair+=(EcoDataBundle(second),)
        options={"primary_index":0,"primary_share":.64}
    params={"target_grid":target}
    if a!=PRIMARY and checked:params["centre_intermediate_target_grid"]=mid
    c=AlgorithmContext(pair,VAR,"continuous",tuple(target.lat.values),tuple(target.lon.values),
                      model_constraints={"unit":"K"},parameters=params)
    return c,d,mid,target,("A",a,[f"source:{i}" for i in range(len(pair))],options),          ("B", LINEAR if a==BIL else ORDINARY,["A"],{})


@pytest.mark.parametrize("method",[PRIMARY,IDW,AREA,BIL])
@pytest.mark.parametrize("variant",[0,1])
def test_exact_centre_recipes_two_clocks_points_or_area(method,variant):
    c,raw,mid,g,A,B=fixture(method,variant)
    ca=c if method==PRIMARY else replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                                          parameters={"target_grid":mid})
    prior=run(ca,graph(A)).data.dataset
    r=run(c,graph(A,B));d=r.data.dataset
    if method==AREA:
        wy=overlap_weights(grid_edges(raw,"lat"),grid_edges(mid,"lat"),latitude=True)
        wx=overlap_weights(grid_edges(raw,"lon"),grid_edges(mid,"lon"))
        area=wy@raw[VAR].values@wx.toarray().T
        np.testing.assert_allclose(prior[VAR].values,area,atol=1e-8,rtol=0)
        assert backend_report(r,AREA)["verified_true_area_intermediate"]
        assert prior[VAR].attrs["spatial_semantics"]=="cell_mean"
    if method==PRIMARY:
        np.testing.assert_allclose(prior[VAR],.64*raw[VAR]+.36*c.sources[1].dataset[VAR],rtol=0,atol=1e-10)
    expected=ref_linear(prior,g) if method==BIL else kriging(prior,g)
    np.testing.assert_allclose(d[VAR].values,expected,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(d.lat,g.lat);np.testing.assert_array_equal(d.lon,g.lon)
    assert d.time.values==raw.time.values and "kriging_variance" not in d
    br=backend_report(r,B[1])
    assert br["boundary_extended_pixels"]==0
    if method!=PRIMARY:
        assert br["destination_area_statistic_verified"] is False
        assert d[VAR].attrs["source_role"]=="model_estimate"
    mod=raw.copy(deep=True);mod[VAR].values[2:6,2:6]+=1.28
    alt=run(replace(c,sources=(EcoDataBundle(mod),*c.sources[1:])),graph(A,B)).data.dataset
    diff=float(abs(d[VAR]-alt[VAR]).max());assert diff>.49
    netcdf(d,VAR)
    print("STATION50V3 "+json.dumps(dict(method=method,variant=variant,A_only=diff,NC=True,
        geometry=list(d[VAR].shape),verified_UTC=str(d.time.values),oracle=float(abs(d[VAR].values-expected).max()))))


@pytest.mark.parametrize("fault,error",[
 ("false-area","true native cell means"),("wrong-cell","supported nested footprints"),
 ("held-geometry","geometry-only"),("wrong-time","different verified UTC"),
 ("outside","strictly inside"),("protected source","finite actual model values"),
])
def test_conservative_area_and_different_ordinary_centres_fail_closed(fault,error):
    c,d,mid,goal,a,b=fixture(AREA)
    if fault=="false-area": d[VAR].attrs["spatial_semantics"]="point_estimate"
    if fault=="wrong-cell":
        mid=mid.copy(deep=True)
        mid.lat_bounds.values[:]+=.0041
    if fault=="held-geometry":mid=mid.assign_attrs(split="holdout")
    if fault=="wrong-time":
        goal=goal.assign_coords(time=goal.time.values+np.timedelta64(11,"m"));goal.time.attrs["time_basis"]="UTC"
    if fault=="outside":goal=goal.assign_coords(lat=goal.lat.values-.14)
    if fault=="protected source":d.attrs["split"]="holdout"
    c=replace(c,parameters={"target_grid":goal,"centre_intermediate_target_grid":mid},
            target_lat=tuple(goal.lat.values),target_lon=tuple(goal.lon.values))
    with pytest.raises(ValueError,match=error):run(c,graph(a,b))


@pytest.mark.parametrize("method",[BIL,IDW,AREA])
def test_desktop_exact_ordinary_or_metpy_centre_pair_auto_binds_two_geometries(method,tmp_path):
    from contextlib import ExitStack
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs

    _,raw,mid,g,a,b=fixture(method)
    work=raw.drop_vars([n for n in raw.data_vars if n.endswith("_bounds")])
    for axis in ("lat","lon"):
        work[axis].attrs.pop("bounds",None)
        old=work[axis].values;dx=old[-1]-old[-2]
        work=work.reindex({axis:np.r_[old,old[-1]+dx,old[-1]+2*dx]},method="nearest")
    if method==AREA:work=bins(work)
    role="centre_intermediate_target_grid"
    vals=[]
    for label in ("first","A-only","ignore-geometry-field"):
        location=tmp_path/label;location.mkdir()
        w=work.copy(deep=True)
        if label=="A-only":w[VAR].values[2:6,2:6]+=1.28
        w.to_netcdf(location/"original-model.nc")
        for key,r in ((role,mid),("target_grid",g)):
            v=r.copy(deep=True).assign_attrs(ecodata_resource_role=key,ecodata_resource_provenance="geometry",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            v["geometry_carrier"]=(("lat","lon"),np.full((v.sizes["lat"],v.sizes["lon"]),3.
                       if label=="ignore-geometry-field" else 1.),dict(units="1"))
            v.to_netcdf(location/(key+".nc"))
        scan,_=Scanner().scan(location)
        ids={};approved={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="original-model.nc" else "geometry_carrier"
            for j,item in enumerate(row["fields"],1):
                if name==item["name"]:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]={"variable_name":name}
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["original-model.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,protocol,approved)
        options=dict(graph=graph(("A",method,[ids["original-model.nc"]],{}),b))
        row=field_workflow_option(options,dict(id="exact-c003-new-raster-geometry",field_workflow_protocol=protocol))
        assert row["resource_bindings"]=={role:ids[role+".nc"],"target_grid":ids["target_grid.nc"]}
        assert {e["role"] for e in row["automatic_connections"]}=={role,"target_grid"}
        if label=="first":
            with ExitStack() as stack,pytest.raises(ValueError,match="protected evaluation"):
                bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,resources=row["resource_bindings"],
                                      registry=platform_registry(),sample_phase="acceptance",variable=VAR)
        verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
        product=selected_result(scan,row)
        receipt,=product["original_report"]
        assert receipt["output_read_back"] and [n["algorithm"] for n in receipt["executed_graph"]["nodes"]]==[method,b[1]]
        with xr.open_dataset(BytesIO(product["files"][0][1])) as f:
            np.testing.assert_array_equal(f.time,raw.time)
            np.testing.assert_array_equal(f.lat,g.lat)
            np.testing.assert_array_equal(f.lon,g.lon)
            vals.append(f[VAR].values.copy())
    np.testing.assert_array_equal(vals[0],vals[2])
    delta=float(abs(vals[0]-vals[1]).max());assert delta>.49
    print("STATION50V3_DESKTOP "+json.dumps(dict(method=method,A_only=delta,NC=True,desktop_development=True,
         unique_checked_geometry=2,formal_acceptance=False,independent_data_geometry_payload_inert=True)))
