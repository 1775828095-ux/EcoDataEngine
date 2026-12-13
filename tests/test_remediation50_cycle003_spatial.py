"""Third repair cycle: genuine cubic, pressure-free temporal, and clipping DAGs."""
from dataclasses import replace
from io import BytesIO
from copy import deepcopy
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import LinearNDInterpolator
from pyproj import Transformer

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from test_remediation50_cycle001_spatial import (
    VAR, STAMP, COARSE, FINAL, MID, QUERY, SOURCE, actual, field, context, put, attrs,
    target, areal, witness, rewrite, op, netcdf, REG,
)
from test_remediation50_cycle002_spatial import particulate
from test_batch021_history_output_directions import graph

PAIR_CUBIC=[
    ("03-072","raster_task.station.pykrige_ordinary","raster_task.spatial.xarray_cubic"),
    ("03-077","spatial.regrid.nearest","raster_task.spatial.xarray_cubic"),
    ("03-097","spatial.xarray_min","spatial.xarray_cubic"),
    ("04-007","spatial.regrid.nearest","spatial.xarray_cubic"),
]


@pytest.mark.parametrize("original_id,a_name",[
    ("03-046","spatial.xarray_max"), ("04-016","spatial.conservative"), ("04-011","fusion.primary_weighted_mean")
])
def test_exact_controlled_nonnegative_projection_stays_on_original_b_grid(original_id,a_name):
    d=particulate()
    if a_name=="spatial.conservative":
        d.pm25.attrs["spatial_semantics"]="cell_mean"
    weighted=a_name=="fusion.primary_weighted_mean"
    axes=SOURCE if weighted else COARSE
    c=context(d,axes,var="pm25",unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":target(axes)})
    a=op("A",a_name)
    if weighted:
        y=d.copy(deep=True).assign_attrs(source_id="independent PM forecast for the blend")
        i,j=np.indices(y.pm25.shape);y.pm25.values[:]+=.25+.07*i-.06*j
        c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(y)))
        a=("A",a_name,["source:0","source:1"],dict(primary_index=0,primary_share=.76))
    b=op("B","raster_task.nonnegative","A")
    q=REG.get(a_name).run(replace(c,parameters={**c.parameters,**a[3]})).data.dataset
    o=field(c,a,b)
    expected=np.maximum(q.pm25.values,0.)
    count=int((q.pm25<0).sum());assert count and np.any(expected>0.)
    np.testing.assert_allclose(o.pm25,expected,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    changed=field(put(c,rewrite(d,var="pm25",block=(slice(3,6),slice(3,6)),jump=3.1)),a,b)
    delta=float(abs(o.pm25-changed.pm25).max());assert delta>.4
    with pytest.raises(ValueError,match="coordinate labels"):
        actual(context(q,FINAL,var="pm25",unit="ug/m3",more={"nonnegative":True}),op("B",b[1]))
    with pytest.raises(ValueError,match="explicitly nonnegative"):
        actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
    netcdf(o,"pm25")
    witness(original_id,A_only=delta,clipped=count,NETCDF=True,physical_support=q.pm25.attrs["spatial_semantics"])


@pytest.mark.parametrize("original_id,a_name,b_name",PAIR_CUBIC)
def test_existing_registered_exact_cubic_uses_real_intermediate_centres(original_id,a_name,b_name):
    d=attrs(areal("point_estimate" if a_name!="spatial.xarray_min" else "cell_mean"))
    axes=COARSE if a_name=="spatial.xarray_min" else MID
    role="raster_cubic_target_grid" if b_name.startswith("raster_task.") else "cubic_target_grid"
    c=context(d,axes,parameters={role:target(QUERY)})
    a,b=op("A",a_name),op("B",b_name,"A")
    live=field(c,a)
    expected=field(context(live,QUERY,parameters={role:target(QUERY)}),op("B",b_name))
    o=field(c,a,b)
    np.testing.assert_allclose(o[VAR],expected[VAR],rtol=0,atol=1e-10)
    assert min(live[VAR].shape)==(4 if a_name=="spatial.xarray_min" else 5)
    assert np.isfinite(o[VAR]).all()
    if a_name=="spatial.xarray_min":
        assert live[VAR].attrs["spatial_semantics"]=="cell_min"
        assert o[VAR].attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    result=field(put(c,rewrite(d)),a,b)
    delta=float(abs(result[VAR]-o[VAR]).max());assert delta>.2
    with pytest.raises(ValueError,match="four source samples"):
        actual(replace(c,target_lat=axes[0][:3],target_lon=axes[1][:3]),a,b)
    netcdf(o,VAR)
    witness(original_id,A_only=delta,used_registered_native_centres=list(live[VAR].shape),NETCDF=True)


def test_true_maximum_is_not_an_areal_mean_in_legacy_conservative():
    d=attrs(areal("cell_mean"))
    c=context(d,COARSE)
    a=op("A","spatial.xarray_max")
    b=op("B","spatial.conservative","A")
    p=field(c,a)
    assert p[VAR].attrs["spatial_semantics"]=="cell_max"
    delta=float(abs(field(put(c,rewrite(d,block=(slice(2,4),slice(2,4)))),a)[VAR]-p[VAR]).max())
    assert delta>1.
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(c,a,b)
    t=context(p,(tuple(COARSE[0][::2]),tuple(COARSE[1][::2])))
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(t,op("B",b[1]))
    independent=field(put(t,d),op("B",b[1]))
    assert independent[VAR].shape==(2,2) and np.isfinite(independent[VAR]).all()
    netcdf(independent,VAR);netcdf(p,VAR)
    witness("03-082",A_changed=delta,hard_physical_guard=True,independent_actual_B=True,NETCDF=True)


def test_a_legitimate_model_range_projection_precedes_bounded_real_gap_repair():
    from test_batch034_native_pm_projection_and_linear_gaps import fixture
    d,c,_,_=fixture()
    v=c.variable
    d[v].attrs.update(physical_variable="vegetation_area_fraction",units="1",valid_min=0.,valid_max=1.)
    i,j=np.indices(d[v].shape[-2:])
    d[v].values[0]=.48+.021*i+.018*j
    d[v].values[0,2,2]=np.nan
    donor_ring=((1,2),(2,1),(2,3),(3,2))
    for y,x in donor_ring:
        d[v].values[0,y,x]=.94  # valid source fraction; product envelope narrower than [0,1].
    c=replace(put(c,d),model_constraints={"unit":"1"},parameters={"target_valid_range":[0.,.8]})
    a=op("A","constraint.declared_range_projection")
    b=op("B","reconstruction.grid_gap_linear","A",grid_gap_recovery=True,grid_gap_interior_only=True)
    projected=field(c,a)
    p=projected[v].values[0];assert p[1,2]==.8 and np.isnan(p[2,2])
    z=field(c,a,b)
    assert z.grid_gap_recovered[0,2,2] and int(z.grid_gap_recovered.sum())==1
    assert z[v].attrs["areal_support_status"]=="unverified_centre_estimate"
    lx,ly=np.meshgrid(d.lon.values,d.lat.values)
    projector=Transformer.from_crs("EPSG:4326","EPSG:32649",always_xy=True)
    gx,gy=projector.transform(lx,ly)
    finite=np.isfinite(p)
    ref=LinearNDInterpolator(np.column_stack([gx[finite],gy[finite]]),p[finite])
    np.testing.assert_allclose(z[v].values[0,2,2],ref(gx[2,2],gy[2,2]),rtol=0,atol=1e-10)
    moved=d.copy(deep=True)
    for y,x in donor_ring:
        moved[v].values[0,y,x]=.62
    yy=field(put(c,moved),a,b)
    delta=float(abs(yy[v]-z[v]).values[0,2,2]);assert delta>.05
    invalid=d.copy(deep=True);invalid[v].values[0,1,2]=1.05
    with pytest.raises(ValidationError,match="超出声明物理范围"):
        actual(put(c,invalid),a,b)
    edge=d.copy(deep=True);edge[v].values[0,0,0]=np.nan
    with pytest.raises(ValueError,match="Interior-only"):
        actual(put(c,edge),a,b)
    np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
    netcdf(z,v)
    witness("04-002",actual_clipped=4,actual_gap_filled=1,A_only_at_gap=delta,NETCDF=True,
            malformed_raw_source_still_rejected=True)


def test_temporal_semantics_single_site_keeps_true_clock_and_nearest_missing_estimate():
    stamps=STAMP+np.arange(8)*np.timedelta64(1,"h")
    vals=np.asarray([280.4,281.8,np.nan,285.4,282.0,283.5,284.,285.])
    d=xr.Dataset({VAR:("time",vals,dict(data_kind="continuous",units="K",physical_variable="air_temperature",
          temporal_semantics="interval_mean",spatial_semantics="point_estimate")),
          "time_bounds":(("time","bounds"),np.column_stack([stamps,stamps+np.timedelta64(1,"h")]))},
          coords=dict(time=stamps,lat=31.41,lon=-105.66),
          attrs=dict(source_id="actual verified single location model temperature",station_id="known-local-site",
                     time_basis="UTC",source_role="forecast",crs="EPSG:4326"))
    d.time.attrs.update(timezone="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2024-02-29"
    c=AlgorithmContext((EcoDataBundle(d),),VAR,"continuous",model_constraints={"unit":"K"})
    a=op("A","temporal.semantic",target_time_frequency="1h")
    b=op("B","baseline.temporal_nearest","A")
    stage=field(c,a)
    assert stage[VAR].values[2]!=stage[VAR].values[2]
    out=field(c,a,b)
    assert out[VAR].values[2]==stage[VAR].values[1] and out[VAR+"__recovered"].values[2]
    np.testing.assert_array_equal(out.time,stage.time)
    np.testing.assert_array_equal(out.time,stamps)  # Preserve reporting convention, while verifying true CF bounds.
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(out.lat,d.lat);np.testing.assert_array_equal(out.lon,d.lon)
    revised=d.copy(deep=True);revised[VAR].values[1]+=.8
    out1=field(put(c,revised),a,b)
    delta=float(out1[VAR].values[2]-out[VAR].values[2]);assert delta==pytest.approx(.8)
    with pytest.raises(ValidationError,match="空间坐标"):
        actual(replace(put(c,d.drop_vars(["lat","lon"])),target_lat=(31.,32.),target_lon=(-106.,-105.)),a,b)
    netcdf(out,VAR)
    witness("03-056",A_only_reconstructed_K=delta,actual_located_one_site=True,NETCDF=True,
            projected_grid_not_faked=True,interval_labels_correct=True)


def cubic_source(support="point_estimate"):
    # 10x10 full input and 8x8 contiguous development window. The actual
    # coarse knots in the reviewed test do not rely on the reserved edge.
    lat=31.125+.25*np.arange(10)
    lon=-105.875+.25*np.arange(10)
    y,x=lat[:,None]-31.,lon[None,:]+106.
    data=xr.Dataset({VAR:(("lat","lon"),282.5+2.3*y+.77*x+.12*x*y+.16*x*x,
       dict(units="K",physical_variable="air_temperature",temporal_semantics="interval_mean",
            spatial_semantics=support,data_kind="continuous"))},
        coords=dict(lat=lat,lon=lon,time=xr.DataArray(STAMP,attrs=dict(timezone="UTC",bounds="time_bounds"))),
        attrs=dict(crs="EPSG:4326",source_role="forecast",time_basis="UTC",source_id="original complete bounded cubic grid"))
    data["time_bounds"]=("bounds",[STAMP,STAMP+np.timedelta64(1,"h")])
    data.time.encoding["units"]=data.time_bounds.encoding["units"]="hours since 2024-02-29"
    return data


def approved_cubic(axes,*,stamp=STAMP,extra=None):
    # The guard accepts known protocol geometry, not unknown/multiple frames.
    return target(axes).assign_attrs(workflow_staged_cubic_target_checked=True,
          workflow_staged_cubic_target_utc=str(stamp.astype("datetime64[ns]")),**(extra or {}))


def test_scoped_cubic_rejects_unknown_support_and_fabricated_area():
    raw=cubic_source()
    a,b=op("A","spatial.regrid.nearest"),op("B","spatial.xarray_cubic","A")
    c=context(raw,MID,parameters={"cubic_target_grid":approved_cubic(QUERY)})
    unknown=raw.copy(deep=True)
    unknown[VAR].attrs["spatial_semantics"]="not_a_supported_underlying_footprint"
    with pytest.raises(ValueError,match="situated modeled raster"):
        actual(put(c,unknown),a,b)
    same=replace(c,parameters={"cubic_target_grid":approved_cubic(MID)})
    with pytest.raises(ValueError,match="already has all exact target centres"):
        actual(same,a,b)
    o=field(c,a,b)
    assert o[VAR].attrs["spatial_semantics"] in {"point_estimate","grid_estimate"}
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(context(o,QUERY),op("B","spatial.conservative"))


@pytest.mark.parametrize("original_id,a_name,b_name",PAIR_CUBIC)
def test_ordinary_desktop_automatically_binds_both_cubic_geometries(tmp_path,original_id,a_name,b_name):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    d=cubic_source("cell_mean" if a_name=="spatial.xarray_min" else "point_estimate")
    axes=COARSE if a_name=="spatial.xarray_min" else MID
    role="raster_cubic_target_grid" if b_name.startswith("raster_task.") else "cubic_target_grid"
    variants=[("original",d),("A_only",rewrite(d)),("payload_changed",d)]
    if original_id=="03-077":
        variants.extend([("wrong_time",d),("out_of_domain",d)])
    out=[]
    for label,raw in variants:
        folder=tmp_path/label;folder.mkdir()
        raw.to_netcdf(folder/"weather.nc")
        for k,a in (("target_grid",axes),(role,QUERY)):
            t=STAMP+np.timedelta64(17,"m") if k==role and label=="wrong_time" else STAMP
            if k==role and label=="out_of_domain":
                a=((*a[0][:-1],axes[0][-1]+.04),a[1])
            meta=dict(source_id="original-staged-"+k,ecodata_resource_role=k,ecodata_resource_provenance="geometry",
                      ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            file=target(a,t).assign_attrs(meta)
            data=np.full((len(a[0]),len(a[1])),89. if label=="payload_changed" else 1.)
            file["footprint"]=xr.DataArray(data,dims=("lat","lon"),attrs={"units":"1"})
            file.to_netcdf(folder/(k+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};approved={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="weather.nc" else "footprint"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]=dict(variable_name=name)
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["weather.nc"]]},dict(target_unit="K"),approved)
        include_training_resources(scan,protocol,approved)
        g=graph(op("A",a_name,ids["weather.nc"]),op("B",b_name,"A"))
        task=dict(id="reviewed_two_stage_cubic",field_workflow_protocol=protocol)
        row=field_workflow_option(dict(graph=g),task)
        assert row["resource_bindings"]=={"target_grid":ids["target_grid.nc"],role:ids[role+".nc"]}
        assert {entry["role"] for entry in row["automatic_connections"]}=={"target_grid",role}
        if label=="original":
            duplicate=deepcopy(protocol)
            src=deepcopy(next(source for source in duplicate["sources"] if source.get("resource_role")==role))
            src.update(id=f"source:{len(duplicate['sources'])}",field_id="D99.F1")
            duplicate["sources"].append(src);duplicate["source_count"]+=1
            with pytest.raises(ValueError,match="More than one"):
                field_workflow_option(dict(graph=g),dict(task,field_workflow_protocol=duplicate))
            with pytest.raises(ValueError,match="not admitted|needs one independently|two checked"):
                field_workflow_option(dict(graph=g,resource_bindings={role:ids["target_grid.nc"]}),task)
        verify(scan,[row])
        if label in {"wrong_time","out_of_domain"}:
            assert not row["field_trial_passed"],row["field_trials"]
            assert ("UTC differs" if label=="wrong_time" else "outside the actual") in str(row["field_trials"])
            continue
        assert row["field_trial_passed"],row["field_trials"]
        result=selected_result(scan,row)
        item,=result["original_report"]
        assert item["output_read_back"] and [n["algorithm"] for n in item["executed_graph"]["nodes"]]==[a_name,b_name]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as reopened:
            np.testing.assert_array_equal(reopened.lat,QUERY[0]);np.testing.assert_array_equal(reopened.lon,QUERY[1])
            np.testing.assert_array_equal(reopened.time,STAMP);np.testing.assert_array_equal(reopened.time_bounds,d.time_bounds)
            assert np.isfinite(reopened[VAR]).all()
            if original_id=="03-097":
                assert reopened[VAR].attrs["spatial_semantics"]=="grid_estimate"
            out.append(reopened[VAR].values.copy())
    np.testing.assert_array_equal(out[0],out[2])
    delta=float(np.max(np.abs(out[0]-out[1])));assert delta>.2
    witness(original_id,desktop_development=True,A_only=delta,NETCDF=True,resources=2,
           payload_values_inert=True,duplicate_and_wrong_role_refused=True,
           wrong_time_and_extent_tried=(original_id=="03-077"))
