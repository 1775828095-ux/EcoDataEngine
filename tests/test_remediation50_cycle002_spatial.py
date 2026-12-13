"""Cycle-two exact physical chain tests and real alternatives to incomplete old fixtures."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.algorithms.raster_reconstruction_task import grid_edges
from ecodata.core.schemas import EcoDataBundle

from test_remediation50_cycle001_spatial import (
    VAR, ROLE as IDW_TARGET, IDW, REG, STAMP, COARSE, FINAL, MID, QUERY, SOURCE,
    actual, field, context, put, attrs, target, areal, witness, independent_idw, rewrite,
    op, netcdf,
)
from test_batch024_prior_exact_spatial import backend_report

AREA='conservative_area_target_grid'


def particulate():
    raw=attrs(areal("grid_estimate")).rename({VAR:"pm25"})
    raw.pm25.attrs.update(units="ug/m3",physical_variable="particulate_matter_2p5")
    i,j=np.indices(raw.pm25.shape)
    raw.pm25.data=-2.5+.46*i+.64*j+.06*i*j
    return raw


@pytest.mark.parametrize("original_id,operation",[
    ("02-071","spatial.xarray_min"),
    ("03-041","spatial.nearest"),
])
def test_actual_model_surface_can_be_projected_on_its_own_axes(original_id,operation):
    d=particulate()
    c=context(d,COARSE,var="pm25",unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":target(COARSE)})
    a,b=op("A",operation),op("B","raster_task.nonnegative","A")
    q=REG.get(a[1]).run(c).data.dataset
    o=field(c,a,b)
    expectation=np.maximum(q.pm25.values,0.)
    assert bool((q.pm25<0).any()) and np.any(expectation>0)
    np.testing.assert_allclose(o.pm25,expectation,rtol=0,atol=1e-10)
    local=rewrite(d,var="pm25",block=(slice(3,6),slice(2,6)),jump=2.76)
    changed=field(put(c,local),a,b)
    response=float(np.max(np.abs(changed.pm25-o.pm25)));assert response>1.
    b_alone=context(q,FINAL,var="pm25",unit="ug/m3",more={"nonnegative":True})
    with pytest.raises(ValueError,match="coordinate labels"):
        actual(b_alone,op("B",b[1]))
    with pytest.raises(ValueError,match="explicitly nonnegative"):
        actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    netcdf(o,"pm25")
    witness(original_id,A_only=response,clipped=int((q.pm25<0).sum()),NETCDF=True,shape=list(o.pm25.shape))


def test_timed_complete_model_blend_then_actual_nonnegative_projection():
    d=particulate()
    stamps=np.asarray([STAMP+np.timedelta64(i,"h") for i in range(3)])
    x=d.drop_vars(["time_bounds","time"]).expand_dims(time=stamps)
    x.pm25.data=np.stack([d.pm25.values+.37*i for i in range(3)])
    x["time_bounds"]=(("time","bounds"),np.column_stack([stamps,stamps+np.timedelta64(1,"h")]))
    x.time.attrs.update(timezone="UTC",bounds="time_bounds")
    x.time.encoding["units"]=x.time_bounds.encoding["units"]="hours since 2024-02-29"
    y=x.copy(deep=True).assign_attrs(source_id="independent second aerosol model")
    i,j=np.indices(y.pm25.shape[-2:])
    y.pm25.data+=.22-.035*i+.18*j
    c=replace(context(x,SOURCE,var="pm25",unit="ug/m3",more={"nonnegative":True}),sources=(EcoDataBundle(x),EcoDataBundle(y)))
    a=("A","fusion.primary_weighted_mean",["source:0","source:1"],dict(primary_index=0,primary_share=.72))
    b=op("B","constraint.series_nonnegative","A")
    mean=.72*x.pm25+.28*y.pm25
    assert bool((mean<0).any()) and bool((mean>0).any())
    o=field(c,a,b)
    np.testing.assert_allclose(o.pm25,np.maximum(mean,0),rtol=0,atol=1e-10)
    edited=x.copy(deep=True);edited.pm25.values[:,4:6,4:6]+=2.6
    z=field(put(c,edited),a,b)
    diff=float(abs(z.pm25-o.pm25).max());assert diff==pytest.approx(2.6*.72)
    with pytest.raises(ValueError,match="nonnegative timed task"):
        actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
    mismatch=y.assign_coords(time=stamps+np.timedelta64(10,"m"))
    with pytest.raises(ValueError,match="align|coordinate|label|interval"):
        actual(replace(c,sources=(c.sources[0],EcoDataBundle(mismatch))),a,b)
    # Negatives are synthetic model artifacts; no measured station values were clipped.
    np.testing.assert_array_equal(o.time_bounds,x.time_bounds)
    netcdf(o,"pm25")
    witness("02-076",A_only=diff,clipped=int((mean<0).sum()),local_times=len(stamps),NETCDF=True)


@pytest.mark.parametrize("original_id,needle,a_name,b_name",[
    ("02-082","median","spatial.xarray_median","spatial.conservative"),
    ("02-095","max","spatial.xarray_max","spatial.regrid.conservative"),
])
def test_hard_guard_on_unrecoverable_area_statistic(original_id,needle,a_name,b_name):
    d=attrs(areal("cell_mean"))
    c=context(d,COARSE)
    a,b=op("A",a_name),op("B",b_name,"A")
    s=field(c,a)
    assert s[VAR].attrs["spatial_semantics"]=="cell_"+needle
    t=COARSE[0][::2],COARSE[1][::2]
    separate=context(s,t)
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(c,a,b)
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(separate,op("B",b_name))
    ref=field(put(separate,d),op("B",b_name))
    assert ref[VAR].shape==(2,2) and np.isfinite(ref[VAR]).all()
    q=field(put(c,rewrite(d,block=(slice(2,4),slice(2,4)))),a)
    diff=float(abs(q[VAR]-s[VAR]).max());assert diff>1.
    netcdf(ref,VAR);netcdf(s,VAR)
    witness(original_id,A_changed=diff,independent_original_area_control=True,guard=True,NETCDF=True)


def test_units_to_pchip_quality_path_preserves_actual_hours_and_celsius():
    from test_raster_pchip_scoped_interval import hour,Y,C
    d=hour(1).assign_attrs(source_id="separate native one hour model measured by test")
    v=next(k for k in d.data_vars if k!="time_bounds")
    c=context(d,(Y,C),var=v,unit="degC")
    a,b=op("A","units.harmonize",target_unit="degC"),op("B","raster_task.pchip","A")
    o=field(c,a,b)
    expected=PchipInterpolator(d.lon,PchipInterpolator(d.lat,d[v].values[0]-273.15,axis=0)(Y),axis=1)(C)
    np.testing.assert_allclose(o[v],expected,rtol=0,atol=1e-10)
    assert o[v].attrs["units"]=="degC"
    d1=rewrite(d,v,jump=2.4,block=(0,slice(1,4),slice(1,4)))
    delta=float(abs(field(put(c,d1),a,b)[v]-o[v]).max());assert delta>.5
    with pytest.raises(ValueError,match="WGS84"):
        actual(put(c,d.assign_attrs(crs="EPSG:3857")),a,b)
    with pytest.raises(ValueError,match="single labelled"):
        actual(put(c,hour(2)),a,b)
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds.values[0])
    netcdf(o,v)
    witness("03-017",A_only=delta,current_unit="degC",native_hours=1,NETCDF=True)


def test_actual_ordinary_from_complete_centres_feeds_core_cubic():
    from scipy.interpolate import RectBivariateSpline
    d=attrs(areal("point_estimate"))
    a,b=op("A","raster_task.station.pykrige_ordinary"),op("B","spatial.xarray_cubic","A")
    c=context(d,MID,parameters={"cubic_target_grid":target(QUERY)})
    q=field(c,a)
    o=field(c,a,b)
    assert q[VAR].shape==(5,5)
    ref=RectBivariateSpline(q.lat.values,q.lon.values,q[VAR].values)(QUERY[0],QUERY[1])
    np.testing.assert_allclose(o[VAR],ref,rtol=0,atol=.0015)  # xarray cubic uses a tolerance on the sparse spline solve.
    standalone=field(context(q,QUERY,parameters={"cubic_target_grid":target(QUERY)}),op("B",b[1]))
    np.testing.assert_allclose(o[VAR],standalone[VAR],rtol=0,atol=1e-10)
    qx=field(put(c,rewrite(d)),a,b)
    diff=float(np.max(np.abs(qx[VAR]-o[VAR])));assert diff>.2
    with pytest.raises(ValueError,match="four source samples"):
        actual(replace(c,target_lat=MID[0][:3],target_lon=MID[1][:3]),a,b)
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    netcdf(o,VAR)
    witness("03-027",A_only=diff,actual_source_centres=[5,5],NETCDF=True)


def test_conservative_to_raster_idw_still_uses_actual_existing_live_values():
    d=attrs(areal())
    y=np.array([31.55,31.85,32.2,32.45]); x=np.array([-105.43,-105.17,-104.84,-104.60])
    c=context(d,COARSE,parameters={IDW_TARGET:target((y,x),STAMP)})
    a,b=op("A","spatial.conservative"),op("B",IDW,"A")
    p=field(c,a)
    o=field(c,a,b)
    assert p[VAR].attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_allclose(o[VAR],independent_idw(p,(y,x)),rtol=0,atol=1e-10)
    assert o[VAR].attrs["spatial_semantics"]=="grid_estimate"
    a_only=float(abs(field(put(c,rewrite(d)),a,b)[VAR]-o[VAR]).max());assert a_only>.2
    with pytest.raises(ValueError,match="no new information|already|不增加信息"):
        actual(replace(c,parameters={}),a,b)
    bad=target((y,x),STAMP+np.timedelta64(10,"m"))
    with pytest.raises(ValueError,match="UTC differs"):
        actual(replace(c,parameters={IDW_TARGET:bad}),a,b)
    netcdf(o,VAR)
    witness("03-040",A_only=a_only,existing_registered=True,NOOP_verified_without_distinct_target=True,NETCDF=True)


def _bounded(c,g):
    coords={}; slices={}
    for axis in ("lat","lon"):
        v=grid_edges(g,axis)[::3]
        assert len(v)==5
        coords[axis]=(v[:-1]+v[1:])*.5
        slices[axis]=v
    q=xr.Dataset(coords=coords,attrs=dict(crs="EPSG:4326",source_id="separate approved output areas 4x4"))
    for axis,e in slices.items():
        q[axis+"_bounds"]=((axis,"vertices"),np.column_stack([e[:-1],e[1:]]))
        q[axis].attrs["bounds"]=axis+"_bounds"
    return q.assign_coords(time=c.sources[0].dataset.time)


def test_qp_becomes_actual_spherical_model_then_new_conservative_area():
    from test_batch059_preview_qp_to_joint_forest import scene
    c,d,g,o,_,_,a,_,_,stamp=scene()
    v=c.variable
    target=_bounded(c,g)
    c=replace(c,parameters={**c.parameters,AREA:target})
    b=op("B","spatial.conservative",a[0])
    z=actual(c,a,b)
    low=z.data.dataset
    qa=backend_report(z,a[1]);bq=backend_report(z,b[1])
    assert qa["coarse_consistency_operator"]=="verified_spherical_cell_area"
    assert bq["upstream_live_spherical_qp"] and bq["actual_spherical_cell_overlap"]
    assert bq["original_coarse_values_reused_as_predictor"] is False
    assert low[v].attrs["spatial_semantics"]=="cell_mean" and low[v].attrs["source_role"]=="model_estimate"
    assert low[v].shape==(6,4,4) and np.isfinite(low[v]).all()
    # Independent solver-side evidence from real spherical QP when paired
    # with an existing different downstream model; no recomputing B from raw coarse.
    from ecodata.algorithms.qp_original_for_selected_joint import prepare_original_area
    solved=REG.get(a[1]).run(prepare_original_area(c,label="Independent test oracle")[0]).data.dataset
    yw=np.diff(np.sin(np.deg2rad(grid_edges(g,"lat")))).reshape(4,3)
    xw=np.diff(np.deg2rad(grid_edges(g,"lon"))).reshape(4,3)
    cells=solved[v].values.reshape(6,4,3,4,3)
    expected=np.einsum("tiajb,ia,jb->tij",cells,yw,xw)/yw.sum(-1)[None,:,None]/xw.sum(-1)[None,None,:]
    np.testing.assert_allclose(low[v],expected,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(low.time,d.time)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(low[axis+"_bounds"],target[axis+"_bounds"])
    alt=o.copy(deep=True)
    alt.loc[(alt.time==pd.Timestamp(stamp)) & (alt.station_id.str.endswith(("7","8","9"))),"value"]+=2.5
    changed=field(replace(c,observations=alt),a,b)
    delta=float(abs(changed[v]-low[v]).max());assert delta>.015
    uncovered=target.copy(deep=True)
    uncovered.lat_bounds.values[0,0]-=.1
    for what,problem,regex in [
        ("missing_cover",uncovered,"Incomplete latitude coverage"),
        ("wrong_utc",target.assign_coords(time=target.time+np.timedelta64(17,"m")),"epochs differ"),
        ("unbounded",target.drop_vars("lat_bounds"),"bounded source"),
        ("protected",target.assign_attrs(split="holdout"),"separately identified"),
        ("alias",target.assign_attrs(source_id=g.attrs["source_id"]),"separately identified"),
        ("same_grid",g.assign_attrs(source_id="new label but exactly same fine cells"),"no new information"),
        ("substitute_values",target.assign(forecast=target.lat*target.lon),"replacement values"),
    ]:
        if what=="wrong_utc":problem.time.attrs["timezone"]="UTC"
        with pytest.raises(ValueError,match=regex):
            actual(replace(c,parameters={**c.parameters,AREA:problem}),a,b)
    with pytest.raises(ValueError,match="spherical|explicit native"):
        actual(put(c,d.drop_vars("lat_bounds")),a,b)
    with pytest.raises(ValueError,match="exact live QP parent"):
        actual(put(c,solved),op("B","spatial.conservative"))
    netcdf(low,v)
    witness("02-077",A_only_station=delta,coarse_values_fixed=True,actual_area=True,NETCDF=True,
            QP_spherical_error=qa["coarse_consistency_max_abs_error"],destination_true_cells=[4,4],
            overlap_reference_max_error=float(abs(low[v]-expected).max()))


def test_conservative_idw_ordinary_desktop_binds_declared_destinations(tmp_path):
    from ecodata.desktop.field_workflows import selected_result, verify
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from test_batch021_history_output_directions import graph

    d=attrs(areal())
    # This controlled case has one true UTC frame and two distinct geometry
    # declarations that remain inside even the development footprint.
    coarse=(COARSE[0][:3],COARSE[1][:3])
    query=((31.42,31.79,32.15),(-105.52,-105.25,-104.86))
    out=[]
    for label,raw in (("actual",d),("A-only",rewrite(d))):
        folder=tmp_path/label;folder.mkdir()
        raw.to_netcdf(folder/"weather.nc")
        for role,axes in (("target_grid",coarse),(IDW_TARGET,query)):
            # A real declared footprint stays separate from the model values.
            file=target(axes,STAMP).assign_attrs(
                source_id="original-conservative-geometry-"+role,ecodata_resource_role=role,
                ecodata_resource_provenance="geometry",ecodata_resource_for=d.attrs["source_id"],
                ecodata_resource_variable=VAR,split="development")
            file["footprint"]=xr.DataArray(np.ones((len(axes[0]),len(axes[1]))),dims=("lat","lon"),
                                          attrs={"units":"1"})
            file.to_netcdf(folder/(role+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};checked={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="weather.nc" else "footprint"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fieldid=f"D{i}.F{j}"
                    ids[row["name"]]=fieldid
                    checked[fieldid]=dict(variable_name=name)
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["weather.nc"]]},dict(target_unit="K"),checked)
        include_training_resources(scan,protocol,checked)
        g=graph(op("A","spatial.conservative",ids["weather.nc"]),op("B",IDW,"A"))
        row=field_workflow_option(dict(graph=g),dict(id="automatic-original-spherical-grid-idw",
                                                   field_workflow_protocol=protocol))
        assert row["resource_bindings"]=={"target_grid":ids["target_grid.nc"],IDW_TARGET:ids[IDW_TARGET+".nc"]}
        assert {entry["role"] for entry in row["automatic_connections"]}=={"target_grid",IDW_TARGET}
        verify(scan,[row])
        assert row["field_trial_passed"],row["field_trials"]
        result=selected_result(scan,row)
        checked_product,=result["original_report"]
        assert checked_product["output_read_back"]
        assert [node["algorithm"] for node in checked_product["executed_graph"]["nodes"]]==["spatial.conservative",IDW]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as got:
            np.testing.assert_array_equal(got.lat,query[0])
            np.testing.assert_array_equal(got.lon,query[1])
            np.testing.assert_array_equal(got.time,STAMP)
            np.testing.assert_array_equal(got.time_bounds,raw.time_bounds)
            assert got[VAR].attrs["source_role"]=="model_estimate" and got[VAR].attrs["spatial_semantics"]=="grid_estimate"
            assert np.isfinite(got[VAR]).all()
            out.append(got[VAR].values.copy())
    delta=float(np.max(np.abs(out[0]-out[1])));assert delta>.2
    witness("03-040",new_desktop_given_graph=True,A_only=delta,NETCDF=True,bound_resources=2)


@pytest.mark.parametrize("consumer", ["spatial.conservative","spatial.regrid.conservative"])
def test_reopened_legacy_qp_cannot_relabel_inherited_cell_average_as_new_areas(consumer):
    from ecodata.desktop.pair_processing import artifact
    from test_batch059_preview_qp_to_joint_forest import scene
    c,d,g,_,_,_,a,_,_,_=scene()
    v=c.variable
    out=field(c,a)
    assert out.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
    assert out[v].attrs["spatial_semantics"]=="cell_mean"  # Inherited old label alone is insufficient.
    terminal=_bounded(c,g)
    prepared=context(out,(tuple(terminal.lat),tuple(terminal.lon)),var=v)
    with pytest.raises(ValueError,match="Legacy equal-count QP"):
        actual(prepared,op("B",consumer))
    file,_=artifact(out,"legacy-q.nc",v)
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        with pytest.raises(ValueError,match="Legacy equal-count QP"):
            actual(put(prepared,reopened.load()),op("B",consumer))
