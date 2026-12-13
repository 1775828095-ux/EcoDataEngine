"""Eighth-direction spatial lane of repair cycle 4, on exact trusted geometry."""
from dataclasses import replace
from io import BytesIO
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

from test_remediation50_cycle001_spatial import (
    VAR, STAMP, COARSE, FINAL, MID, QUERY, SOURCE, actual, field, context, put, attrs,
    target, areal, witness, rewrite, op, netcdf, REG, IDW, independent_idw,
)
from test_remediation50_cycle002_spatial import particulate
from test_remediation50_cycle003_spatial import cubic_source
from test_batch021_history_output_directions import graph
from test_batch024_prior_exact_spatial import backend_report

ROLE="raster_idw_target_grid"
RASTER_CUBIC="raster_cubic_target_grid"
METPY="station.metpy_natural_neighbor"


def test_linear_time_cube_then_cubic_on_actual_complete_bounded_centres():
    from test_raster_pchip_scoped_interval import hour,Y,C
    raw=hour(5).drop_vars("time_bounds")
    raw.time.attrs.pop("bounds",None)
    v=next(iter(raw.data_vars))
    raw[v].attrs.update(temporal_semantics="instantaneous")
    raw.attrs.update(source_id="true independent original temperature model")
    desired=raw.time.values[[0,1,3]]+np.timedelta64(25,"m")
    approved=target((Y,C))
    c=context(raw,(tuple(raw.lat.values),tuple(raw.lon.values)),var=v,
              parameters={"cubic_target_grid":approved,"raster_target_times":list(map(str,desired))})
    a,b=op("A","temporal.raster_linear"),op("B","spatial.xarray_cubic","A")
    p=field(c,a)
    arr=field(c,a,b)
    # Independent temporal reference on the actual supported instants; each
    # spatial slice then numerically matches B standalone on real A values.
    clock_ray=raw[v].interp(time=desired)
    np.testing.assert_allclose(p[v],clock_ray,rtol=0,atol=1e-10)
    manual=field(context(p,(Y,C),var=v,parameters={"cubic_target_grid":approved}),op("B",b[1]))
    np.testing.assert_allclose(arr[v],manual[v],rtol=0,atol=1e-10)
    patch=raw.copy(deep=True);patch[v].values[1,1:4,1:4]+=2.63
    moved=field(put(c,patch),a,b)
    delta=float(abs(moved[v]-arr[v]).max());assert delta>.5
    bad=raw.copy(deep=True);bad[v].values[:,2,2]=np.nan
    with pytest.raises(ValueError,match="finite source cells"):
        actual(put(c,bad),a,b)
    np.testing.assert_array_equal(arr.time,desired)
    netcdf(arr,v)
    witness("04-047",A_only=delta,NETCDF=True,actual_new_UTC_labels=len(desired),incomplete_candidate_refused=True)


def test_live_visible_residual_not_a_measured_area_even_with_complete_alternate_b():
    from test_batch035_two_source_verified_visible_time import fixture
    raw,g,clock=fixture(False)
    v=raw.variable
    a=("A","fusion.visible_anchor_residual",["source:0","source:1"],dict(fine_index=0,residual_strength=.7))
    b=op("B","spatial.regrid.conservative","A")
    p=field(raw,a)
    assert p[v].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    alt=raw.sources[0].dataset.copy(deep=True)
    alt[v].values[1,2,2]+=2.39
    alt_result=field(put(raw,alt),a)
    delta=float(abs(alt_result[v]-p[v]).max());assert delta>.8
    with pytest.raises(ValueError,match="cell_mean or flux|verified areal support"):
        actual(raw,a,b)
    basin=(tuple(p.lat.values[1::2]),tuple(p.lon.values[1::2]))
    test=context(p,basin,var=v)
    with pytest.raises(ValueError,match="cell_mean or flux|verified areal support"):
        actual(test,op("B",b[1]))
    direct=field(put(test,raw.sources[0].dataset),op("B",b[1]))
    assert np.isfinite(direct[v]).all() and direct[v].attrs["spatial_semantics"]=="cell_mean"
    netcdf(p,v);netcdf(direct,v)
    witness("04-057",A_changed=delta,NETCDF=True,no_false_cell_area=True,independent_actual_B=True)


def timed_particulate(support="grid_estimate"):
    raw=particulate()
    raw.pm25.attrs["spatial_semantics"]=support
    epochs=STAMP+np.arange(3)*np.timedelta64(1,"h")
    d=raw.drop_vars(["time_bounds","time"]).expand_dims(time=epochs)
    d.pm25.data=np.stack([raw.pm25.values+.24*i for i in range(len(epochs))])
    d["time_bounds"]=(("time","bounds"),np.column_stack([epochs,epochs+np.timedelta64(1,"h")]))
    d.time.attrs.update(timezone="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2024-02-29"
    return d


def test_units_conversion_and_actual_timed_nonnegative_projection():
    d=timed_particulate()
    d.pm25.data/=1000.
    d.pm25.attrs["units"]="mg/m3"
    c=context(d,SOURCE,var="pm25",unit="ug/m3",more={"nonnegative":True})
    a,b=op("A","units.harmonize",target_unit="ug/m3"),op("B","constraint.series_nonnegative","A")
    z=field(c,a,b)
    assert z.pm25.attrs["units"]=="ug/m3"
    np.testing.assert_allclose(z.pm25,np.maximum(d.pm25.values*1000,0),rtol=0,atol=1e-9)
    moved=field(put(c,rewrite(d,var="pm25",block=(slice(None),slice(4,5),slice(2,4)),jump=.0017)),a,b)
    delta=float(abs(moved.pm25-z.pm25).max());assert delta==pytest.approx(1.7)
    with pytest.raises(ValueError,match="nonnegative timed task"):
        actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
    forbidden=d.copy(deep=True);forbidden.pm25.attrs["units"]="m"
    with pytest.raises(ValueError,match="单位换算|Cannot convert"):
        actual(put(c,forbidden),a,b)
    netcdf(z,"pm25")
    witness("04-066",A_only=delta,actual_clipped=int((d.pm25<0).sum()),NETCDF=True,model_only=True)


def test_timed_nonnegative_projection_then_true_spatial_median_no_1d_promoting():
    d=timed_particulate("cell_mean")
    c=context(d,COARSE,var="pm25",unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":target(COARSE)})
    a,b=op("A","constraint.series_nonnegative"),op("B","spatial.xarray_median","A")
    p=field(c,a)
    z=field(c,a,b)
    truth=np.median(np.maximum(d.pm25.values,0.).reshape(3,4,2,4,2),axis=(2,4))
    np.testing.assert_allclose(z.pm25,truth,rtol=0,atol=1e-9)
    assert float(abs(z.pm25.values-np.median(d.pm25.values.reshape(3,4,2,4,2),axis=(2,4))).max())>.1
    change=rewrite(d,var="pm25",block=(slice(None),slice(2,4),slice(2,4)),jump=1.32)
    delta=float(abs(field(put(c,change),a,b).pm25-z.pm25).max());assert delta==pytest.approx(1.32)
    one=d.isel(lat=0,lon=0)
    with pytest.raises(ValueError,match="two-dimensional"):
        actual(put(c,one),a,b)
    assert z.pm25.attrs["spatial_semantics"]=="cell_median"
    np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
    netcdf(z,"pm25")
    witness("04-077",A_only=delta,NETCDF=True,pre_projection_changed_median=True,actual_model_cube=True)


SPATIAL=[
    ("04-085","spatial.nearest",IDW),
    ("04-087","spatial.xarray_max","raster_task.spatial.xarray_cubic"),
    ("04-090","spatial.xarray_median",IDW),
]


@pytest.mark.parametrize("original_id,a_name,b_name",SPATIAL)
def test_exact_existing_spatial_projections_to_a_distinct_approved_raster(original_id,a_name,b_name):
    statistical="xarray" in a_name
    d=attrs(areal("cell_mean" if statistical else "grid_estimate"))
    axes=COARSE if statistical else MID
    role=ROLE if b_name==IDW else RASTER_CUBIC
    c=context(d,axes,parameters={role:target(QUERY,STAMP if role==ROLE else None)})
    a,b=op("A",a_name),op("B",b_name,"A")
    p=field(c,a)
    o=field(c,a,b)
    if role==ROLE:
        np.testing.assert_allclose(o[VAR],independent_idw(p,QUERY),rtol=0,atol=1e-10)
        with pytest.raises(ValueError,match="no new information|already|不增加信息"):
            actual(replace(c,parameters={}),a,b)
        with pytest.raises(ValueError,match="UTC differs"):
            actual(replace(c,parameters={role:target(QUERY,STAMP+np.timedelta64(17,"m"))}),a,b)
    else:
        one=field(context(p,QUERY,parameters={role:target(QUERY)}),op("B",b_name))
        np.testing.assert_allclose(o[VAR],one[VAR],rtol=0,atol=1e-10)
        with pytest.raises(ValueError,match="four source samples"):
            actual(replace(c,target_lat=axes[0][:3],target_lon=axes[1][:3]),a,b)
    assert o[VAR].attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    delta=float(abs(field(put(c,rewrite(d)),a,b)[VAR]-o[VAR]).max());assert delta>.3
    netcdf(o,VAR)
    witness(original_id,A_only=delta,NETCDF=True,physical_B_footprint=[4,4],backend="existing_registered")


def metpy_actual_descriptor():
    from test_metpy_verified_epoch import context as test_case
    c=test_case()
    grid=c.sources[0].dataset.copy(deep=True).assign_attrs(source_id="independently surveyed latitude geometry model")
    epoch=grid.time.values
    mid=((31.29,31.49,31.69,31.93),(-104.81,-104.61,-104.39,-104.18))
    later=((31.37,31.60,31.87),(-104.72,-104.44,-104.25))
    observed=c.observations.copy()
    observed["station_id"]=[f"independent-natural-{i}" for i in range(len(observed))]
    observed["qc_flag"]="VALID";observed["variable"]="air_temperature"
    observed.attrs.update(source_id="distinct independent point thermometers",source_role="measured",
                          crs="EPSG:4326",temporal_semantics="instantaneous",time_basis="UTC")
    stage=target(mid,epoch).assign_attrs(source_id="actual survey grid stage A")
    terminal=target(later,epoch).assign_attrs(source_id="actual model IDW geometry stage B")
    return grid,mid,later,observed,stage,terminal,epoch


def test_verified_live_metpy_handoffs_fit_to_a_and_only_modeled_centres_to_b():
    grid,mid,later,obs,stage,terminal,t=metpy_actual_descriptor()
    c=replace(context(grid,mid,parameters={"target_grid":stage,ROLE:terminal,"observation_crs":"EPSG:4326"}),
              observations=obs)
    a,b=op("A",METPY),op("B",IDW,"A")
    x=actual(c,a,b)
    p=field(c,a);o=x.data.dataset
    report=backend_report(x,IDW)
    assert report["live_original_measured_metpy_fit_parent"] and report["raw_measured_fit_shared_with_idw"] is False
    assert report["used_modeled_centres_not_observations"] and report["boundary_extended_pixels"]==0
    np.testing.assert_allclose(o[VAR],independent_idw(p,later),rtol=0,atol=1e-10)
    np.testing.assert_array_equal(o.time,t)
    assert o[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    modified=obs.copy(deep=True);modified.loc[1:3,"value"]+=1.72
    new_a=field(replace(c,observations=modified),a)
    new_b=field(replace(c,observations=modified),a,b)
    da=float(abs(new_a[VAR]-p[VAR]).max());db=float(abs(new_b[VAR]-o[VAR]).max());assert min(da,db)>.1
    np.testing.assert_allclose(field(put(c,rewrite(grid,jump=80.,block=(slice(None),slice(None)))),a,b)[VAR],o[VAR],rtol=0,atol=0)
    netcdf(o,VAR);netcdf(p,VAR)
    saved,_=artifact(p,"separate-old-metpy-only.nc",VAR)
    with xr.open_dataset(BytesIO(saved[1])) as old:
        detached=replace(put(c,old.load()),observations=None)
        with pytest.raises(ValueError,match="actual live MetPy parent"):
            actual(detached,op("B",IDW))
    no_measured=replace(c,observations=None)
    with pytest.raises(ValueError,match="observation|观测|不足"):
        actual(no_measured,a,b)
    held=obs.copy(deep=True);held.loc[0,"split"]="holdout"
    with pytest.raises(ValueError,match="complete actual same-UTC|fewer|minimum"):
        actual(replace(c,observations=held),a,b)
    for check,issue in [
        (target(later,t+np.timedelta64(17,"m")),"UTC differs"),
        (terminal.assign_attrs(source_id=obs.attrs["source_id"]),"independently approved geometry"),
        (terminal.assign_attrs(source_id=stage.attrs["source_id"]),"independently approved geometry"),
        (terminal.assign_attrs(split="holdout"),"finite UTC model raster"),
        (target(((*later[0][:-1],mid[0][-1]+.03),later[1]),t),"outside the actual"),
    ]:
        with pytest.raises(ValueError,match=issue):
            actual(replace(c,parameters={**c.parameters,ROLE:check}),a,b)
    without=replace(c,parameters={k:v for k,v in c.parameters.items() if k!=ROLE})
    for attempted in (without,replace(without,target_lat=later[0],target_lon=later[1])):
        with pytest.raises(ValueError,match="dedicated independent target geometry"):
            actual(attempted,a,b)
    bad_stage=stage.assign_coords(lat=[31.055,*mid[0][1:],32.16])
    with pytest.raises(ValueError,match="complete actual same-UTC measured fit"):
        actual(replace(c,parameters={**c.parameters,"target_grid":bad_stage}),a,b)
    witness("05-015",A_only_station_effect=da,A_only_to_B=db,NETCDF=True,
            bare_background_payload_inert=True,independent_geometry=True,registered_only=True)


@pytest.mark.parametrize("original_id,a_name,b_name",SPATIAL)
def test_ordinary_desktop_binds_independent_geometries_for_three_existing_routes(tmp_path,original_id,a_name,b_name):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    statistic="xarray" in a_name
    d=cubic_source("cell_mean" if statistic else "grid_estimate")
    axes=COARSE if statistic else MID
    role=ROLE if b_name==IDW else RASTER_CUBIC
    variants=[("original",d),("A_only",rewrite(d)),("payload",d)]
    if original_id=="04-090":variants.append(("outside",d))
    results=[]
    for key,source in variants:
        path=tmp_path/key;path.mkdir()
        source.to_netcdf(path/"model.nc")
        query=((*QUERY[0][:-1],axes[0][-1]+.08),QUERY[1]) if key=="outside" else QUERY
        for kind,new in (("target_grid",axes),(role,query)):
            declared=target(new,STAMP).assign_attrs(
                source_id="independent spatial geometry "+kind,ecodata_resource_role=kind,
                ecodata_resource_provenance="geometry",ecodata_resource_for=d.attrs["source_id"],
                ecodata_resource_variable=VAR,split="development")
            grid_values=np.full((len(new[0]),len(new[1])),12.7 if key=="payload" else 1.)
            declared["geometry_payload"]=xr.DataArray(grid_values,dims=("lat","lon"),attrs={"units":"1"})
            declared.to_netcdf(path/(kind+".nc"))
        inv,_=Scanner().scan(path)
        fields={};approved={}
        for i,row in enumerate(inv["rows"],1):
            name=VAR if row["name"]=="model.nc" else "geometry_payload"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fields[row["name"]]=idx=f"D{i}.F{j}"
                    approved[idx]=dict(variable_name=name)
        protocol=make_field_workflow_protocol(inv,{"fields":[fields["model.nc"]]},dict(target_unit="K"),approved)
        include_training_resources(inv,protocol,approved)
        g=graph(op("A",a_name,fields["model.nc"]),op("B",b_name,"A"))
        request=dict(id="ordinary-approved-two-stage-geometry",field_workflow_protocol=protocol)
        proposal=field_workflow_option(dict(graph=g),request)
        assert proposal["resource_bindings"]=={"target_grid":fields["target_grid.nc"],role:fields[role+".nc"]}
        if key=="original":
            ambiguous=deepcopy(protocol)
            duplicate=deepcopy(next(item for item in ambiguous["sources"] if item.get("resource_role")==role))
            duplicate.update(id=f"source:{len(ambiguous['sources'])}",field_id="D99.F1")
            ambiguous["sources"].append(duplicate);ambiguous["source_count"]+=1
            with pytest.raises(ValueError,match="More than one"):
                field_workflow_option(dict(graph=g),dict(request,field_workflow_protocol=ambiguous))
        verify(inv,[proposal])
        if key=="outside":
            assert not proposal["field_trial_passed"] and "outside the actual model" in str(proposal["field_trials"])
            continue
        assert proposal["field_trial_passed"],proposal["field_trials"]
        output=selected_result(inv,proposal)
        item,=output["original_report"]
        assert item["output_read_back"] and [x["algorithm"] for x in item["executed_graph"]["nodes"]]==[a_name,b_name]
        with xr.open_dataset(BytesIO(output["files"][0][1])) as restored:
            assert np.isfinite(restored[VAR]).all()
            np.testing.assert_array_equal(restored.lat,QUERY[0]);np.testing.assert_array_equal(restored.lon,QUERY[1])
            np.testing.assert_array_equal(restored.time,STAMP);np.testing.assert_array_equal(restored.time_bounds,d.time_bounds)
            assert restored[VAR].attrs["spatial_semantics"]=="grid_estimate"
            results.append(restored[VAR].values.copy())
    np.testing.assert_array_equal(results[0],results[2])
    value=float(np.max(abs(results[0]-results[1])));assert value>.3
    witness(original_id,desktop_development=True,A_only=value,NETCDF=True,geometry_payload_inert=True,declared_geometries=2)
