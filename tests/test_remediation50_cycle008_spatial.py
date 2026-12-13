"""Exact C8 physical handoffs, alternate complete cases and persisted numerics."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.ndimage import median_filter

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from ecodata.io.structures import table_dataset
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch024_prior_exact_spatial import backend_report
from test_batch029_qa_native_nearest_snapshot import fixture as quality_fixture
from test_batch029_single_pressure_timed_linear_gap import scene
from test_reconstruction_area_estimand import timed_grid, bounded as real_bounds, LAT, LON, DATES
from test_areal_support_boundaries import _area_temperature
from test_remediation50_cycle001_spatial import (
    VAR, STAMP, COARSE, actual, field, context, put, attrs, areal, witness,
    op, netcdf,
)
from test_remediation50_cycle005_spatial import identity_target

QUALITY="fusion.quality_aware"
VISIBLE="fusion.visible_anchor_residual"
RESIDUAL="fusion.residual"
CONSERVATIVE="spatial.conservative"
NEAR="spatial.nearest"
RNEAR="raster_task.spatial.nearest"
RBIL="raster_task.spatial.bilinear"
N_GEOM="raster_nearest_target_grid"
B_GEOM="raster_bilinear_target_grid"
PRESS="vertical.metpy"
MED="spatial.median_filter"
MIN="spatial.xarray_min"
TNEAR="baseline.temporal_nearest"


def nearest_oracle(field, axes):
    return np.asarray(field)[np.ix_(*[abs(np.asarray(field[a])[:,None]-np.asarray(q)[None,:]).argmin(0)
                         for a,q in zip(("lat","lon"),axes)])]


def test_quality_to_native_nearest_uses_same_pm25_unit_and_real_measured_A_support():
    for i in (0,1):
        c=quality_fixture()
        roots=[]
        for j,b in enumerate(c.sources):
            d=b.dataset.copy(deep=True)
            d.attrs.update(source_role="simulation",source_id=f"independent-QA-ensemble-{j}")
            d.pm25.attrs.update(source_role="simulation",physical_variable="pm25")
            if i:
                d.pm25.values[2:5,2:6]+=.37+j*.18
            roots.append(EcoDataBundle(d))
        c=replace(c,sources=tuple(roots))
        d=roots[0].dataset
        q=tuple(tuple(axis.values[[1,3,5]]+(0.14+i*.19)*np.diff(axis.values)[0]) for axis in (d.lat,d.lon))
        c=replace(c,target_lat=q[0],target_lon=q[1])
        a,b=("A",QUALITY,["source:0","source:1"],{}),op("B",NEAR,"A")
        p=field(c,a);z=field(c,a,b)
        np.testing.assert_allclose(z.pm25,nearest_oracle(p.pm25,q),rtol=0,atol=1e-6)
        assert np.isfinite(z.pm25).all() and z.pm25.attrs["units"]==p.pm25.attrs["units"]
        assert z.pm25.attrs["spatial_semantics"]=="grid_estimate"
        assert "fusion_uncertainty" not in z
        old=nearest_oracle(d.pm25,q)
        e=float(abs(z.pm25-old).max());assert e>.08
        obs=c.observations.copy(deep=True);obs.loc[obs.index[0],"value"]+=1.43
        dz=float(abs(field(replace(c,observations=obs),a,b).pm25-z.pm25).max());assert dz>.01
        bad=c.observations.assign(time=c.observations.time+pd.Timedelta(minutes=29))
        with pytest.raises(ValueError,match="timestamp"):
            field(replace(c,observations=bad),a,b)
        netcdf(z,"pm25")
        witness("08-079",variant=i+1,REGISTERED=True,SAME_PM25_UNIT=True,measured_only_A_delta_B=dz,
                effect_vs_raw_no_QA=e,NETCDF=True)


def true_pairwise_cell_mean(native, var):
    # Integrate the nested 2x2 source-cell mean based on spherical cell
    # strip area. This is not the arithmetic mean of point locations.
    f=native[var].values
    lat=np.abs(np.diff(np.sin(np.deg2rad(native.lat_bounds.values)),axis=1))[:,0]
    lon=np.abs(np.diff(np.deg2rad(native.lon_bounds.values),axis=1))[:,0]
    w=lat[:,None]*lon[None,:]
    shape=(*f.shape[:-2],3,2,3,2)
    return (f*w).reshape(shape).sum(axis=(-3,-1))/w.reshape(3,2,3,2).sum(axis=(1,3))


def test_visible_anchor_cannot_turn_filled_centre_estimates_into_conservative_cells():
    for i in (0,1):
        fine=timed_grid(np.array(LAT)+i*.027,np.array(LON)+i*.019,
                        f"complete true native fine cell support {i}",(0,2))
        coarse=timed_grid(29.95+np.arange(3)*.675+i*.027,109.95+np.arange(3)*.675+i*.019,
                          f"complete independent coarse observations {i}",(0,1,2))
        coarse.temperature.values+=.25+i
        wanted=(tuple(fine.lat.values),tuple(fine.lon.values))
        c=replace(context(fine,wanted,var="temperature"),sources=(EcoDataBundle(fine),EcoDataBundle(coarse)),
                  parameters={"raster_target_times":list(map(str,DATES.values))})
        a,b=("A",VISIBLE,["source:0","source:1"],dict(fine_index=0,residual_strength=.8)),op("B",CONSERVATIVE,"A")
        p=field(c,a);assert np.isfinite(p.temperature).all() and p.temperature.shape==(3,6,6)
        assert p.temperature.attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        bumped=coarse.copy(deep=True);bumped.temperature.values[1]+=.73
        delta=float(abs(field(replace(c,sources=(c.sources[0],EcoDataBundle(bumped))),a).temperature-p.temperature).max())
        assert delta>.2
        with pytest.raises(ValueError,match="verified areal support|cell_mean or flux"):
            actual(c,a,b)
        nc,_,_=export_dataset_as(p,"centre-not-area","NetCDF","temperature")
        q=(tuple(fine.lat.values.reshape(3,2).mean(1)),tuple(fine.lon.values.reshape(3,2).mean(1)))
        raw=replace(context(fine,q,var="temperature"),parameters={})
        numeric=field(raw,op("B",CONSERVATIVE))
        assert numeric.temperature.shape==(2,3,3) and np.isfinite(numeric.temperature).all()
        np.testing.assert_allclose(numeric.temperature,true_pairwise_cell_mean(fine,"temperature"),atol=1e-8,rtol=0)
        with xr.open_dataset(BytesIO(nc)) as checked:
            assert checked.temperature.attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
            with pytest.raises(ValueError,match="verified areal support|cell_mean or flux"):
                actual(put(raw,checked.load()),op("B",CONSERVATIVE))
        witness("09-002",variant=i+1,actual_A_fill_response_K=delta,no_false_area=True,
                positive_independent_true_area_control=True,NETCDF=True)


def test_residual_from_independent_measured_points_cannot_promote_model_centres_to_area():
    for i in (0,1):
        v="temperature"
        d=real_bounds(_area_temperature(np.asarray(LAT)+i*.024,np.asarray(LON)+i*.018,
                                        source_id=f"independent area background {i}"))
        t=pd.Timestamp(d.time.values)
        y,x=np.meshgrid(np.array([30.13,30.56,30.97])+i*.017,
                        np.array([110.15,110.57,110.99])+i*.012,indexing="ij")
        pos=y.ravel();lon=x.ravel()
        obs=pd.DataFrame(dict(latitude=pos,longitude=lon,station_id=[f"{i}-point-{j}" for j in range(9)],
            variable="air_temperature",unit="K",time=[t.tz_localize("UTC").isoformat()]*9,split="train",
            qc_flag="VALID",value=279+2.9*(pos-30)+3.1*(lon-110)+i*.4+np.sin(pos*2)))
        def stations(table):
            return table_dataset(table,crs="EPSG:4326").assign_attrs(source_id=f"independent surveyed measurements {i}",
                source_role="measured",time_basis="UTC",temporal_semantics="instantaneous",
                ecodata_resource_role="observations",ecodata_resource_provenance="measured",
                ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable="temperature")
        q=(tuple(d.lat.values.reshape(3,2).mean(1)),tuple(d.lon.values.reshape(3,2).mean(1)))
        c=context(d,q,var=v)
        c=replace(c,sources=(c.sources[0],EcoDataBundle(stations(obs))),observations=obs)
        a,b=("A",RESIDUAL,["source:0","source:1"],{}),op("B",CONSERVATIVE,"A")
        p=field(c,a);assert p[v].attrs["spatial_semantics"]=="grid_estimate" and np.isfinite(p[v]).all()
        next_obs=obs.copy();next_obs.loc[4,"value"]+=1.6
        changed=field(replace(c,observations=next_obs,sources=(c.sources[0],EcoDataBundle(stations(next_obs)))),a)
        delta=float(abs(changed[v]-p[v]).max());assert delta>.1
        for con in (c,replace(c,parameters={"spatial_semantics":"cell_mean"})):
            with pytest.raises(ValueError,match="cell_mean or flux|verified areal support"):
                actual(con,a,b)
        raw=context(d,q,var=v)
        z=field(raw,op("B",CONSERVATIVE));assert z[v].attrs["spatial_semantics"]=="cell_mean"
        np.testing.assert_allclose(z[v],true_pairwise_cell_mean(d,v),atol=1e-8,rtol=0)
        netcdf(p,v);netcdf(z,v)
        witness("09-011",variant=i+1,actual_measured_only_A_delta_K=delta,not_verified_area=True,
                independent_true_area_B_cells=int(z[v].size),NETCDF=True)


def nearest_case(i,method):
    d=attrs(areal("grid_estimate"))
    d[VAR].attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT, source_role="simulation")
    d.attrs["source_role"]="simulation"
    if i:
        d[VAR].values[:]+=np.indices(d[VAR].shape)[0]*.71
    axes=tuple(np.asarray(d[k]) for k in ("lat","lon"))
    mid=tuple(tuple(ax[[1,3,5,6]]+.125*(ax[1]-ax[0])*(1 if i else -1)) for ax in axes)
    # Offset the final centres differently from the originals. This ensures
    # the two operations do not reduce to a single raw nearest or linear call.
    query=tuple(tuple(np.asarray(m)[[0,1,2]]+np.diff(ax)[0]*np.asarray([1.09,.57,.54])) for ax,m in zip(axes,mid))
    role=N_GEOM if method==RNEAR else B_GEOM
    stage=identity_target(mid,f"verified first grid {i}",STAMP)
    final=identity_target(query,f"independent second grid {i}",STAMP)
    c=context(d,mid,parameters={"target_grid":stage,role:final})
    return d,c,stage,final,mid,query,role


@pytest.mark.parametrize("ident,method",[("09-007",RNEAR),("09-014",RBIL)])
def test_scoped_native_nearest_then_real_independent_raster_target(ident,method):
    for i in (0,1):
        d,c,g,h,mid,q,role=nearest_case(i,method)
        a,b=op("A",NEAR),op("B",method,"A")
        old=field(replace(c,parameters={"target_grid":g}),a,b)
        before=field(c,a)
        assert np.array_equal(old.lat,mid[0]) and np.array_equal(old.lon,mid[1])
        np.testing.assert_array_equal(old[VAR],before[VAR])
        p=actual(c,a,b);z=p.data.dataset
        assert backend_report(p,method)["used_actual_nearest_centres"]
        assert z.attrs["algorithm_id"]==method
        truth=nearest_oracle(before[VAR],q) if method==RNEAR else before[VAR].interp(lat=list(q[0]),lon=list(q[1]))
        np.testing.assert_allclose(z[VAR],truth,rtol=0,atol=1e-9)
        raw=nearest_oracle(d[VAR],q) if method==RNEAR else d[VAR].interp(lat=list(q[0]),lon=list(q[1]))
        effect=float(abs(z[VAR]-raw).max());assert effect>.06
        source=d.copy(deep=True);source[VAR].values[2:7,2:7]+=1.31
        response=float(abs(field(put(c,source),a,b)[VAR]-z[VAR]).max());assert response>.4
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        assert z[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        netcdf(z,VAR)
        for target,why in ((h.assign_attrs(source_id=g.attrs["source_id"]),"distinct geometry identities"),
                           (h.assign_attrs(split="test"),"geometry-only"),
                           (h.assign_coords(time=STAMP+np.timedelta64(13,"m")),"different verified UTC|verified UTC geometry"),
                           (h.assign_coords(lat=[*q[0][:-1],mid[0][-1]+.1]),"outside the actual")):
            with pytest.raises(ValueError,match=why):
                actual(replace(c,parameters={"target_grid":g,role:target}),a,b)
        with pytest.raises(DAGError,match="no new information") as skipped:
            actual(replace(c,parameters={"target_grid":g,role:identity_target(mid,"same centers independent file",STAMP)}),a,b)
        assert skipped.value.details["no_operation"]["executed"] is False
        with pytest.raises(ValueError,match="actual live native nearest|actual live mean producer"):
            actual(put(c,before),op("B",method))
        with pytest.raises(ValueError,match="destination area support"):
            actual(replace(c,model_constraints={"unit":"K","target_spatial_semantics":"cell_mean"}),a,b)
        witness(ident,variant=i+1,numeric_vs_only_geometry_same_grid_baseline=effect,A_only_delta_B=response,
                NETCDF=True,old_B_was_same_grid=True,exact_same_centres_skipped=True)


def pressure_case(i):
    d=scene().isel(time=(0 if i==0 else 2)).rename({"t":VAR}).copy(deep=True)
    d.attrs.update(source_id=f"physically modeled atmospheric pressure profile {i}",source_role="simulation",crs="EPSG:4326")
    d[VAR].attrs.update(physical_variable="air_temperature",source_role="simulation",spatial_semantics="grid_estimate")
    d[VAR].values[:,3,3]+=np.asarray([3.8,2.1,4.4])
    d[VAR].values[:,5,4]+=np.asarray([2.1,3.9,1.6])
    if i:
        d=d.drop_vars("time_bounds");d.time.attrs.pop("bounds",None)
        d[VAR].attrs["temporal_semantics"]="instantaneous"
        d=d.assign_coords(pressure=d.pressure*100)
        d.pressure.attrs.update(units="Pa",standard_name="air_pressure",positive="down",axis="Z")
    level=(875. if i==0 else 86500.)
    vert=op("A",PRESS,vertical_coordinate="pressure",target_levels=[level])
    return d,context(d,(tuple(d.lat.values),tuple(d.lon.values))),vert,op("B",MED,"A"),level


def test_actual_metpy_pressure_then_true_local_median_on_one_selected_plane():
    for i in (0,1):
        d,c,a,b,level=pressure_case(i)
        p=field(c,a)
        r=actual(c,a,b);z=r.data.dataset
        assert z.pressure.dims==() and z.pressure.item()==level
        assert z.pressure.attrs["units"]==d.pressure.attrs["units"]
        assert z[VAR].dims==("lat","lon")
        np.testing.assert_allclose(z[VAR],median_filter(p[VAR].isel(pressure=0).values,3,mode="reflect"),rtol=0,atol=1e-10)
        assert np.array_equal(z.time,d.time)
        if "time_bounds" in d:
            np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        else:
            assert "time_bounds" not in z
        delta_d=d.copy(deep=True);delta_d[VAR].values[1,1:6,1:6]+=2.03
        delta=float(abs(field(put(c,delta_d),a,b)[VAR]-z[VAR]).max());assert delta>.4
        raw=float(abs(z[VAR]-d[VAR].isel(pressure=1,drop=True)).max());assert raw>.5
        assert backend_report(r,MED)["selected_pressure"]["value"]==level
        assert z.attrs["algorithm_id"]==MED
        assert z[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        netcdf(z,VAR)
        with pytest.raises(ValueError,match="exactly one actual MetPy pressure|explicitly selected physical pressure"):
            actual(c,(a[0],a[1],a[2],{**a[3],"target_levels":[level,float(d.pressure.values[1])]}),b)
        with pytest.raises(ValueError,match="actual live MetPy|execution record|Finite continuous 2D"):
            actual(put(c,p),op("B",MED))
        local=d.copy(deep=True);local.time.attrs["timezone"]="Asia/Shanghai"
        with pytest.raises(ValueError,match="verified UTC|physical UTC"):
            actual(put(c,local),a,b)
        witness("09-044",variant=i+1,A_only_delta_B=delta,vs_near_raw_level=raw,exact_selected_pressure=level,NETCDF=True)


def hour_min_case(i, *, complete=False,hours=None):
    d=attrs(areal("cell_mean")); d=d.drop_vars("time_bounds").drop_vars("time")
    n=hours or (13 if i==0 else 15)
    time=pd.date_range("2025-04-08T18:00",periods=n,freq="h").to_numpy()+np.timedelta64(i*53,"D")
    clock=np.arange(n)
    vals=np.asarray(d[VAR])[None,:,:]+(.93*np.sin(clock*2*np.pi/24)+.011*clock)[:,None,None]
    vals=vals.copy()
    if not complete:
        vals[4 if not i else 8]=np.nan
    d[VAR]=(("time","lat","lon"),vals,dict(d[VAR].attrs,temporal_semantics="instantaneous",source_role="simulation"))
    d=d.assign_coords(time=xr.DataArray(time,dims="time",attrs={"timezone":"UTC"}))
    d.attrs.update(source_role="simulation",time_basis="UTC")
    q=tuple(tuple(np.asarray(d[k]).reshape(4,2).mean(1)) for k in ("lat","lon"))
    geo=real_bounds(identity_target(q,f"independent fixed nested minimum bins {i}"))
    c=context(d,q,parameters={"target_grid":geo})
    return d,c,geo


def test_actual_fixed_hourly_bin_min_then_nearest_fills_gaps_from_A_not_raw():
    for i in (0,1):
        d,c,geo=hour_min_case(i)
        a,b=op("A",MIN),op("B",TNEAR,"A")
        p=field(c,a)
        w=d[VAR].values.reshape(len(d.time),4,2,4,2).min((2,4))
        np.testing.assert_allclose(p[VAR],w,rtol=0,atol=1e-10)
        gap=4 if not i else 8
        assert np.isnan(p[VAR].values[gap]).all()
        r=actual(c,a,b);z=r.data.dataset
        # The existing nearest kernel resolves equidistant donors exactly
        # once; a gap's expected donor is earlier in chronological order.
        w[gap]=w[gap-1]
        np.testing.assert_allclose(z[VAR],w,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(z.time,d.time)
        receipt=backend_report(r,TNEAR)
        assert receipt["actual_hourly_spatial_bin_minimum"] and receipt["filled"]==16
        assert z.attrs["algorithm_id"]==TNEAR and receipt["native_hourly_grid"] is False
        assert z[VAR].attrs["spatial_semantics"]=="grid_estimate"
        assert z[VAR].attrs["spatial_statistic"]=="sample_min"
        assert z[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        for dim in ("lat","lon"):
            np.testing.assert_allclose(z[dim+"_bounds"],geo[dim+"_bounds"],atol=1e-10,rtol=0)
        alt=d.copy(deep=True);alt[VAR].values[gap-1,:2,:2]+=.93
        change=(field(put(c,alt),a,b)[VAR]-z[VAR]).values
        np.testing.assert_allclose(change[gap,0,0],.93,rtol=0,atol=1e-10)
        assert np.argwhere(abs(change)>1e-10).tolist()==[[gap-1,0,0],[gap,0,0]]
        netcdf(z,VAR)
        witness("09-068",variant=i+1,A_only_delta_newly_filled_B_pixel=float(change[gap,0,0]),
                valid_same_bin_hours=len(z.time),new_filled_B_grid_centres=16,NETCDF=True)


def test_hourly_minimum_short_fixed_bin_scope_refuses_unsupported_inputs_and_skips_complete():
    d,c,g=hour_min_case(0)
    a,b=op("A",MIN),op("B",TNEAR,"A")
    whole,complete,_=hour_min_case(0,complete=True)
    with pytest.raises(DAGError,match="no new information") as skipped:
        actual(complete,a,b)
    assert skipped.value.details["no_operation"]["retained_values"]==13*16
    with pytest.raises(DAGError,match="no new information"):
        actual(replace(complete,parameters={**complete.parameters,
            "_approved_hourly_minimum_locked_window":{"start":"2025-04-08","stop":"2025-04-12"}}),a,b)
    shifted=d.assign_coords(time=xr.DataArray(d.time.values+np.arange(len(d.time))*np.timedelta64(3,"m"),
                                             dims="time",attrs={"timezone":"UTC"}))
    held=d.assign(split=("time",["train"]*4+["holdout"]+["train"]*8))
    edge=d.copy(deep=True);edge[VAR].values[0]=np.nan
    partial=d.copy(deep=True);partial[VAR].values[4,0,0]=280.
    aliases=d.copy(deep=True);aliases[VAR].attrs["spatial_semantics"]="point_estimate"
    for ds,why in [(shifted,"regular actual UTC"),(held,"unprotected modeled"),(edge,"between verified"),
                   (partial,"wholly missing"),(aliases,"unprotected modeled")]:
        with pytest.raises(ValueError,match=why):
            actual(put(c,ds),a,b)
    # Forged area: B operates on the scientific sample minimum, not a
    # destination areal statistic, even if every bin has located bounds.
    with pytest.raises(ValueError,match="not area predictions"):
        actual(replace(c,model_constraints={"unit":"K","target_spatial_semantics":"cell_mean"}),a,b)
    wrong=g.copy(deep=True)
    wrong.lat_bounds.values[1,1]+=.05;wrong.lat_bounds.values[2,0]+=.05
    with pytest.raises(ValueError,match="fully supported footprints"):
        actual(replace(c,parameters={"target_grid":wrong}),a,b)
    archived=field(c,a)
    with pytest.raises(ValueError,match="requires original identified"):
        actual(put(c,archived),op("B",TNEAR))
    with pytest.raises(ValueError,match="unchanged, regular actual UTC"):
        actual(replace(c,parameters={**c.parameters,"raster_target_times":[str(d.time.values[4])]}),a,b)
    witness("09-068",COMPLETE_INPUT_TYPED_SKIP=True,checked_partial_edge_held_instant_bins=True)


def desktop_option(folder, raw, geometries, steps):
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from test_batch021_history_output_directions import graph

    folder.mkdir()
    raw.to_netcdf(folder/"weather.nc")
    for role,data,payload in geometries:
        f=data.assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                 ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR,split="development").copy()
        f["geometry_description"]=xr.DataArray(np.full((f.sizes["lat"],f.sizes["lon"]),payload),
                  dims=("lat","lon"),attrs=dict(units="1"))
        f.to_netcdf(folder/(role+".nc"))
    scan,_=Scanner().scan(folder)
    ids={};checked={}
    for i,row in enumerate(scan["rows"],1):
        name=VAR if row["name"]=="weather.nc" else "geometry_description"
        for j,f in enumerate(row["fields"],1):
            if f["name"]==name:
                fid=f"D{i}.F{j}";ids[row["name"]]=fid
                checked[fid]=dict(variable_name=name)
    protocol=make_field_workflow_protocol(scan,{"fields":[ids["weather.nc"]]},dict(target_unit="K"),checked)
    include_training_resources(scan,protocol,checked)
    a,b=steps
    g=graph((a[0],a[1],[ids["weather.nc"]],a[3]),b)
    option=field_workflow_option(dict(graph=g),dict(id="automatically-bound-C8",field_workflow_protocol=protocol))
    return scan,option,ids


def desktop_export(scan,option,expected_steps,receipts=None):
    from ecodata.desktop.field_workflows import selected_result,verify

    verify(scan,[option])
    assert option["field_trial_passed"],option["field_trials"]
    selected=selected_result(scan,option)
    receipt,=selected["original_report"]
    assert receipt["output_read_back"]
    if receipts is not None:
        receipts.append(receipt)
    assert [row["algorithm"] for row in receipt["executed_graph"]["nodes"]]==expected_steps
    with xr.open_dataset(BytesIO(selected["files"][0][1]),decode_coords="all") as f:
        return f.load()


@pytest.mark.parametrize("ident,method",[("09-007",RNEAR),("09-014",RBIL)])
def test_ordinary_desktop_given_graph_binds_two_stages_with_numeric_A_use(tmp_path,ident,method):
    d,c,g,h,mid,q,role=nearest_case(0,method)
    a,b=op("A",NEAR),op("B",method,"A")
    alt=d.copy(deep=True);alt[VAR].values[2:6,2:6]+=.86
    z=[]
    for key,raw,payload in [("both",d,1.),("change_A",alt,1.),("geometry_inert",d,872.)]:
        scan,choice,ids=desktop_option(tmp_path/key,raw,[("target_grid",g,payload),(role,h,payload)],(a,b))
        assert choice["resource_bindings"]=={"target_grid":ids["target_grid.nc"],role:ids[role+".nc"]}
        got=desktop_export(scan,choice,[NEAR,method])
        np.testing.assert_array_equal(got.lat,q[0]);np.testing.assert_array_equal(got.lon,q[1])
        np.testing.assert_array_equal(got.time_bounds,d.time_bounds)
        assert got[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        z.append(got[VAR].values)
    np.testing.assert_array_equal(z[0],z[2])
    delta=float(abs(z[0]-z[1]).max());assert delta>.2
    witness(ident,DESKTOP_GIVEN_GRAPH=True,A_ONLY_DELTA=delta,geometry_only_payload_inert=True,NETCDF=True)


def test_ordinary_desktop_given_graph_pressure_enters_median_as_verified_surface(tmp_path):
    d,c,a,b,p=pressure_case(0)
    scan,choice,_=desktop_option(tmp_path/"pressure",d,[],(a,b))
    got=desktop_export(scan,choice,[PRESS,MED])
    expected=field(c,a,b)
    np.testing.assert_array_equal(got[VAR],expected[VAR])
    assert got.pressure.item()==p and got.pressure.attrs["units"]=="hPa"
    np.testing.assert_array_equal(got.time,d.time)
    assert got[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    witness("09-044",DESKTOP_GIVEN_GRAPH=True,UNCHANGED_UTC=True,NETCDF=True)


def test_ordinary_desktop_hourly_model_binds_fixed_bins_without_using_target_pixels(tmp_path):
    d,c,g=hour_min_case(0,hours=15*24)
    a,b=op("A",MIN),op("B",TNEAR,"A")
    outputs=[]; receipts=[]
    for label,payload in [("nominal",3.4),("unused_description",123.9)]:
        scan,choice,ids=desktop_option(tmp_path/label,d,[("target_grid",g,payload)],(a,b))
        assert choice["resource_bindings"]=={"target_grid":ids["target_grid.nc"]}
        got=desktop_export(scan,choice,[MIN,TNEAR],receipts)
        formal=receipts[-1]["formal_acceptance"]
        assert formal["score"]["status"]=="not_scored"
        assert [item["algorithm"] for item in formal["graph"]["nodes"]]==[MIN,TNEAR]
        assert choice["sample_plan"]["status"]=="locked"
        held=choice["sample_plan"]["acceptance"]
        assert held["days"]>=5 and str(d.time.values[4].astype("datetime64[D]"))<held["start_day"]
        if label=="nominal":
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.desktop import workflow_sampling
            from ecodata.desktop.field_workflows import execute

            lock=scan["_workflow_sample_locks"][(choice["task"],choice["scope"]["variable"])]
            registry=platform_registry()
            plan=workflow_sampling.prepare(scan,choice,registry,locked=lock)
            file,_,assessment=execute(scan,choice,registry=registry,plan=plan,window=lock.window,
                                      frozen_graph=choice["_workflow_frozen"]["graph"])
            node=next(x for x in assessment["trace"] if x["operation"]==TNEAR)
            skip=node["outputs"]["field"]["metadata"]["report"]
            assert skip["phase_preserved_actual_parent"] and not skip["executed"]
            assert skip["status"]=="SKIPPED_NO_NEW_INFORMATION" and assessment["acceptance_score"]["status"]=="not_scored"
            with xr.open_dataset(BytesIO(file[1]),decode_coords="all") as checked:
                actual_minimum=field(c,a).sel(time=checked.time)
                np.testing.assert_array_equal(checked[VAR],actual_minimum[VAR])
                assert VAR+"__recovered" not in checked
        np.testing.assert_array_equal(got.lat,g.lat);np.testing.assert_array_equal(got.lon,g.lon)
        np.testing.assert_array_equal(got[VAR],field(c,a,b)[VAR].sel(time=got.time))
        assert d.time.values[4] in got.time.values
        assert got[VAR].attrs["spatial_statistic"]=="sample_min"
        assert np.count_nonzero(got[VAR+"__recovered"])==16
        outputs.append(got)
    np.testing.assert_array_equal(outputs[0][VAR],outputs[1][VAR])
    witness("09-068",DESKTOP_GIVEN_GRAPH=True,UNUSED_GEOMETRY_PAYLOAD=True,RECOVERED=16,NETCDF=True,
            LOCKED_NUMERIC_SCORE_NOT_REQUESTED=True,LOCKED_COMPLETE_WINDOW_RETENTION=True)
