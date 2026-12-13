"""C9: typed spatial custody, independent platform controls and numerical readback."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import PchipInterpolator

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch024_prior_exact_spatial import backend_report
from test_batch025_native_hourly_grid_recovery import native
from test_remediation50_cycle001_spatial import VAR, actual, field, context, put, op, witness, netcdf
from test_remediation50_cycle005_spatial import identity_target
from test_remediation50_cycle007_spatial import station_case,local_history,independent_calendar_estimates
from test_remediation50_cycle008_spatial import pressure_case
from test_reconstruction_area_estimand import bounded

KNN="baseline.temporal_calendar_knn"
BIL="spatial.regrid.bilinear"
CRS="bridge.reproject_crs"
RASTER_LIN="temporal.raster_linear"
PCHIP="raster_task.pchip"
NEAR="baseline.temporal_nearest"
PRESS="vertical.metpy"
CLIP="raster_task.nonnegative"
TLINE="baseline.temporal_linear"
POINTS="bridge.grid_to_points"
FFILL="baseline.temporal_ffill"
MAX="spatial.xarray_max"


def kcase(i):
    d,h=station_case(i,60)
    d=d.assign_coords(lat=31.46+i*5,lon=-104.65-i*12.5)
    h=h.assign_coords(lat=d.lat,lon=d.lon)
    ident=f"survey-supported-station-C9-{i}"
    h.attrs["station_id"]=d.attrs["station_id"]=ident
    gaps=[6,23,34] if i==0 else [8,22,33]
    d[VAR].values[gaps]=np.nan
    return d,h,gaps


def test_true_hourly_single_survey_site_calendar_knn_remains_one_site_not_a_grid():
    for i in (0,1):
        d,h,gaps=kcase(i)
        y=tuple(float(d.lat)+np.array([-.1,.08]));x=tuple(float(d.lon)+np.array([-.11,.07]))
        hctx=local_history(d,h)
        c=replace(hctx,target_lat=y,target_lon=x,
                  parameters={**hctx.parameters,"target_grid":identity_target((y,x),"independent requested grid geometry")})
        a,b=op("A",KNN),op("B",BIL,"A")
        p=field(c,a)
        np.testing.assert_allclose(p[VAR].values[gaps],independent_calendar_estimates(h,p.time.values[gaps]),atol=1e-9,rtol=0)
        assert p[VAR].dims==("time",) and p.lat.dims==p.lon.dims==()
        with pytest.raises(ValueError,match="rectilinear lat and lon dimensions|rectilinear grid"):
            actual(c,a,b)
        different=h.copy(deep=True);different[VAR].values+=.92
        q=field(local_history(d,different),a)
        np.testing.assert_allclose(q[VAR].values[gaps]-p[VAR].values[gaps],.92,rtol=0,atol=1e-9)
        held=h.assign(split=("time",np.where(np.arange(len(h.time))==3,"holdout","train")))
        with pytest.raises(ValueError,match="outside the training split"):
            actual(local_history(d,held),a)
        model=native().rename({"x":VAR}).drop_vars("uncertainty").isel(time=1,drop=False)
        axes=tuple(tuple(np.array(model[k])[1:-1]+.14) for k in ("lat","lon"))
        true=field(context(model,axes),op("B",BIL))
        assert true[VAR].dims==("lat","lon") and np.isfinite(true[VAR]).all()
        netcdf(p,VAR);netcdf(true,VAR)
        witness("09-069",variant=i+1,actual_KNN_gaps_filled=len(gaps),earlier_measured_hours=len(h.time),
                actual_B_hard_guard_one_site=True,true_independent_B_2d=True,NETCDF=True)


def test_calendar_knn_changes_only_a_registered_series_project_real_scalar_geometry_not_a_raster():
    for i in (0,1):
        d,h,gaps=kcase(i)
        c=local_history(d,h)
        a,b=op("A",KNN),op("B",CRS,"A",target_crs="EPSG:32613" if i==0 else "EPSG:32611")
        p=field(c,a)
        out=actual(c,a,b);z=out.data.dataset
        expected=Transformer.from_crs("EPSG:4326",z.attrs["crs"],always_xy=True).transform(float(d.lon),float(d.lat))
        np.testing.assert_allclose([float(z.x),float(z.y)],expected,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(z[VAR],p[VAR])
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        assert z[VAR].dims==("time",) and z.x.dims==z.y.dims==()
        assert backend_report(out,CRS)["geometry_only"] and not backend_report(out,CRS)["resampled_values"]
        alt=h.copy(deep=True);alt[VAR].values-=.64
        changed=field(local_history(d,alt),a,b)
        np.testing.assert_allclose((changed[VAR]-z[VAR]).values[gaps],-.64,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(changed.x,z.x)
        with pytest.raises(ValueError,match="rectilinear grid|actual live"):
            actual(put(c,p),op("B",CRS,target_crs="EPSG:32613"))
        with pytest.raises(DAGError,match="no new information") as skip:
            actual(c,a,op("B",CRS,"A",target_crs="EPSG:4326"))
        assert skip.value.details["no_operation"]["executed"] is False
        with pytest.raises(ValueError,match="area of use"):
            actual(c,a,op("B",CRS,"A",target_crs="EPSG:32632"))
        with xr.open_dataset(BytesIO(export_dataset_as(z,"projected-verified-single-site","NetCDF",VAR)[0]),decode_coords="all") as f:
            xr.testing.assert_equal(f[VAR],z[VAR]);np.testing.assert_array_equal(f.x,z.x);np.testing.assert_array_equal(f.y,z.y)
        witness("09-094",variant=i+1,B_geometric_point_only=True,A_KNN_earlier_history_changes_values=.64,
                independent_ACTUAL_UTC_intervals=len(z.time),geometry_exact_PYPROJ=True,NETCDF=True)


def native_case(i):
    d=native().rename({"x":VAR})
    d=d.drop_vars("uncertainty").copy(deep=True)
    d.attrs["source_id"]=f"independent actual regional hourly model {i}"
    if i:
        d=d.assign_coords(time=d.time+np.timedelta64(59,"D"));d.time.attrs.update(timezone="UTC")
        d[VAR].values[:]+=np.arange(len(d.time))[:,None,None]*.51+np.sin(d.lat.values[None,:,None]*3)
    return d


def test_actual_native_hourly_nearest_to_bilinear_uses_restored_plane():
    for i in (0,1):
        d=native_case(i)
        y,x=(tuple(np.array(d[k])[[0,1,2]]+.11+i*.027) for k in ("lat","lon"))
        c=context(d,(y,x),parameters={"target_grid":identity_target((y,x),f"independent true B reporting supports {i}")})
        a,b=op("A",NEAR),op("B",BIL,"A")
        p=field(c,a);r=actual(c,a,b);z=r.data.dataset
        np.testing.assert_allclose(z[VAR],p[VAR].interp(lat=list(y),lon=list(x)),atol=1e-9,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        assert np.isfinite(z[VAR]).all() and z[VAR].attrs["spatial_semantics"]=="grid_estimate"
        provenance=z[z[VAR].attrs["native_temporal_recovery_provenance"]]
        assert provenance.dims==("time","recovery_source_lat","recovery_source_lon")
        assert provenance.sum()==16
        bumped=d.copy(deep=True);bumped[VAR].values[1]+=.83
        diff=(field(put(c,bumped),a,b)[VAR]-z[VAR]).values
        np.testing.assert_allclose(diff[2],.83,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(diff[[0,3,4,5,6]],0)
        with pytest.raises(ValueError,match="regular unique actual UTC"):
            bad=d.copy(deep=True);bad.time.attrs["timezone"]="CST";actual(put(c,bad),a,b)
        netcdf(z,VAR)
        witness("09-089",variant=i+1,existing_actual_native_grid=True,B_at_native_recovered_hour_response_K=.83,
                original_recovery_plane_retained=16,NETCDF=True)


def raster_linear_case(i):
    d=native_case(i).isel(time=[0,1,3,4,5,6]).copy(deep=True)
    d[VAR].values[:]+=np.sin(d.lat.values[None,:,None]*2)+.33*np.cos(d.lon.values[None,None,:]*4)
    t=d.time.values[1]+np.timedelta64(37+7*i,"m")
    xy=tuple(tuple(np.asarray(d[k])[[0,1,2]]+.18+i*.03) for k in ("lat","lon"))
    g=identity_target(xy,f"independent PCHIP target {i}",t)
    c=context(d,xy,parameters={"raster_target_times":[str(t)],"target_grid":g})
    return d,c,t,xy,g


def test_real_new_raster_linear_utc_snapshot_to_separable_pchip():
    for i in (0,1):
        d,c,t,(y,x),g=raster_linear_case(i)
        a,b=op("A",RASTER_LIN),op("B",PCHIP,"A")
        p=field(c,a);r=actual(c,a,b);z=r.data.dataset
        v=d[VAR].interp(time=t).values
        np.testing.assert_allclose(p[VAR].isel(time=0),v,atol=1e-9,rtol=0)
        expected=PchipInterpolator(d.lon,PchipInterpolator(d.lat,v,axis=0)(y),axis=1)(x)
        np.testing.assert_allclose(z[VAR],expected,atol=1e-9,rtol=0)
        assert z.time.dims==() and z.time.values==t
        assert z[VAR].attrs["spatial_semantics"]=="grid_estimate"
        assert backend_report(r,PCHIP)["exact_singleton_snapshot"] is True
        previous=PchipInterpolator(d.lon,PchipInterpolator(d.lat,d[VAR].isel(time=1),axis=0)(y),axis=1)(x)
        assert float(abs(previous-z[VAR]).max())>.045
        bumped=d.copy(deep=True);bumped[VAR].values[1,:3,:3]+=1.63
        diff=float(abs(field(put(c,bumped),a,b)[VAR]-z[VAR]).max());assert diff>.3
        netcdf(z,VAR)
        witness("09-084",variant=i+1,actual_new_UTC=str(t),A_only_B_delta=diff,NETCDF=True)


def pm_pressure(i):
    d,_,a,_,p=pressure_case(i)
    z,y,x=np.indices(d[VAR].shape)
    values=.77+.19*z+.32*y+.15*x+.08*np.sin(x)
    values[:,2,2]=np.array([-.52,-.45,-.31])-.15*i
    values[:,3,3]=np.array([-.38,-.27,-.21])-.10*i
    d=d.drop_vars(VAR)
    d["pm25"]=(("pressure","lat","lon"),values,dict(physical_variable="pm25",units="ug m-3",
        spatial_semantics="grid_estimate",temporal_semantics="interval_mean" if "time_bounds" in d else "instantaneous",
        source_role="simulation",data_kind="continuous"))
    c=context(d,(tuple(d.lat.values),tuple(d.lon.values)),var="pm25",unit="ug m-3",more=dict(nonnegative=True))
    return d,c,a,op("B",CLIP,"A"),p


def test_exact_real_metpy_selected_pressure_nonnegative_pm_model_only():
    for i in (0,1):
        d,c,a,b,pressure=pm_pressure(i)
        # Inspect actual MetPy values before applying final-output quality.
        # Standalone A is not an accepted nonnegative Q/C product.
        p=field(replace(c,model_constraints={"unit":"ug m-3"}),a)
        r=actual(c,a,b);z=r.data.dataset
        v=p.pm25.isel(pressure=0).values
        assert (v<0).any() and np.all(z.pm25>=0)
        np.testing.assert_allclose(z.pm25,np.maximum(v,0),atol=1e-10,rtol=0)
        assert z.pressure.dims==() and z.pressure.item()==pressure and z.pressure.attrs["units"]==d.pressure.attrs["units"]
        np.testing.assert_array_equal(z.time,d.time)
        if "time_bounds" in d:np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        assert backend_report(r,CLIP)["negative_projection_count"]==2
        bumped=d.copy(deep=True);bumped.pm25.values[1,1,1]+=.92
        diff=float(abs(field(put(c,bumped),a,b).pm25-z.pm25).max());assert diff>.4
        with pytest.raises(ValueError,match="explicitly nonnegative physical"):
            actual(replace(c,model_constraints={"unit":"ug m-3"}),a,b)
        crosses=d.copy(deep=True);crosses.pm25.values[1,2,2]+=1.8
        cross=field(put(c,crosses),a,b).pm25
        assert float(z.pm25.values[2,2])==0. and float(cross.values[2,2])>.3
        assert float(cross.values[3,3])==0.  # B still executed at a separate negative cell.
        no=d.copy(deep=True);no.pm25.values[:,2,2]=.2;no.pm25.values[:,3,3]=.3
        with pytest.raises(DAGError,match="no new information") as skip:
            actual(put(c,no),a,b)
        assert skip.value.details["no_operation"]["executed"] is False
        measured=d.assign_attrs(source_role="measured").copy(deep=True);measured.pm25.attrs["source_role"]="measured"
        with pytest.raises(ValueError,match="model pressure|measured data"):
            actual(put(c,measured),a,b)
        with pytest.raises(ValueError,match="actual upstream|Finite 2D"):
            actual(put(c,p),op("B",CLIP))
        netcdf(z,"pm25")
        witness("09-098",variant=i+1,A_only_B_change=diff,exact_selected_pressure=pressure,
                original_clip_count=2,A_only_crosses_real_B_floor=float(cross.values[2,2]),stayed_model_and_UTC=True,NETCDF=True)


def geometry_points(d,i):
    return xr.Dataset(coords=dict(point=np.arange(3),lat=("point",[.46,.91,1.37+i*.1]),
        lon=("point",[.42+i*.07,1.51,.94])),attrs=dict(source_id=f"separate surveyed stations geometry {i}",
        source_role="target_geometry",crs="EPSG:4326",ecodata_resource_provenance="geometry"))


def test_true_hourly_grid_linear_then_point_bridge_not_fake_observations():
    for i in (0,1):
        d=native_case(i)
        g=geometry_points(d,i)
        c=replace(context(d,(None,None)),sources=(EcoDataBundle(d),EcoDataBundle(g)))
        a=op("A",TLINE)
        b=("B",POINTS,["A","source:1"],dict(method="linear"))
        p=field(c,a);r=actual(c,a,b);z=r.data.dataset
        want=p[VAR].interp(lat=xr.DataArray(g.lat.values,dims="point"),lon=xr.DataArray(g.lon.values,dims="point"))
        np.testing.assert_allclose(want,z[VAR],rtol=0,atol=1e-10)
        assert z[VAR].dims==("time","point") and z[VAR].attrs["spatial_semantics"]=="point_estimate"
        np.testing.assert_array_equal(z.time,d.time)
        changed=d.copy(deep=True);changed[VAR].values[1]+=.74
        diff=field(put(c,changed),a,b)[VAR]-z[VAR]
        np.testing.assert_allclose(diff.isel(time=2),.37,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(diff.isel(time=[0,3,4,5,6]),0)
        netcdf(z,VAR)
        witness("09-099",variant=i+1,existing_numeric_support=True,changed_only_A_donor_new_B_points=.37,
                sampled_model_not_observed=True,NETCDF=True)


def test_true_native_hours_ffill_then_coarse_bin_maximum_uses_recovery():
    for i in (0,1):
        d=native_case(i)
        q=tuple(tuple(np.asarray(d[ax]).reshape(2,2).mean(1)) for ax in ("lat","lon"))
        g=bounded(identity_target(q,f"independent exact geographical max bin target {i}"))
        c=context(d,q,parameters={"target_grid":g})
        a,b=op("A",FFILL),op("B",MAX,"A")
        p=field(c,a);r=actual(c,a,b);z=r.data.dataset
        expected=p[VAR].values.reshape(7,2,2,2,2).max((2,4))
        np.testing.assert_allclose(z[VAR],expected,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        changed=d.copy(deep=True);changed[VAR].values[1,:2,:2]+=.93
        diff=(field(put(c,changed),a,b)[VAR]-z[VAR]).values
        assert np.argwhere(abs(diff)>1e-10).tolist()==[[1,0,0],[2,0,0]]
        np.testing.assert_allclose(diff[2,0,0],.93,atol=1e-9,rtol=0)
        assert z[VAR].attrs.get("spatial_statistic") in {"max","sample_max"}
        netcdf(z,VAR)
        witness("10-027",variant=i+1,actual_Math_B_bin_max_from_forward_filled_A=.93,actual_Coarse_B_cells=4,NETCDF=True)


def test_reviewed_live_pchip_refuses_false_dates_and_boundary_clamping():
    d,c,t,(y,x),g=raster_linear_case(0)
    a,b=op("A",RASTER_LIN),op("B",PCHIP,"A")
    dates=c.parameters["raster_target_times"]
    for params,why in [
      ({**c.parameters,"target_grid":g.assign_coords(time=xr.DataArray(t+np.timedelta64(13,"m"),attrs={"timezone":"UTC"}))},
         "exactly the new UTC"),
      ({**c.parameters,"raster_target_times":[str(d.time.values[0]-np.timedelta64(13,"m"))]},
         "bracketed"),
      ({**c.parameters,"raster_target_times":[dates[0],str(t+np.timedelta64(11,"m"))]},
         "one real instantaneous UTC"),
    ]:
        with pytest.raises(ValueError,match=why):
            actual(replace(c,parameters=params),a,b)
    outside=(tuple(np.r_[y[:2],d.lat.values[-1]+.1]),x)
    wrong=identity_target(outside,"independent outside request",t)
    with pytest.raises(ValueError,match="outside the actual"):
        actual(replace(c,target_lat=outside[0],parameters={**c.parameters,"target_grid":wrong}),a,b)
    same=tuple(tuple(d[k].values) for k in ("lat","lon"))
    with pytest.raises(DAGError,match="no new information") as skip:
        actual(replace(c,target_lat=same[0],target_lon=same[1],
            parameters={**c.parameters,"target_grid":identity_target(same,"exact same recovered map",t)}),a,b)
    assert skip.value.details["no_operation"]["executed"] is False


def test_live_point_geometry_wrong_clock_alias_outside_or_measurements_are_not_used():
    d=native_case(0);g=geometry_points(d,0)
    c=context(d,(None,None));a=op("A",TLINE);b=("B",POINTS,["A","source:1"],dict(method="linear"))
    wrong=g.assign_coords(time=xr.DataArray(d.time.values+np.timedelta64(6,"m"),dims="time",attrs={"timezone":"UTC"}))
    for geom,why in [(wrong,"different verified UTC"),
                     (g.assign_attrs(source_id=d.attrs["source_id"]),"independent approved"),
                     (g.assign_coords(lat=("point",[.46,.91,9.])),"supported by the actual grid"),
                     (g.assign(measured_temperature=("point",[294.,278.,288.])),"geometry-only"),
                     (g.assign(split=("point",["train","holdout","train"])),"geometry-only")]:
        with pytest.raises(ValueError,match=why):
            actual(replace(c,sources=(c.sources[0],EcoDataBundle(geom))),a,b)


def test_forward_filled_max_is_source_sample_statistic_not_fresh_areal_extreme():
    d=native_case(0)
    q=tuple(tuple(np.array(d[k]).reshape(2,2).mean(1)) for k in ("lat","lon"))
    g=bounded(identity_target(q,"exact WGS84 final aggregation cells"))
    c=context(d,q,parameters={"target_grid":g})
    a,b=op("A",FFILL),op("B",MAX,"A")
    result=actual(c,a,b);ds=result.data.dataset
    assert ds[VAR].attrs["spatial_statistic"]=="sample_max" and ds[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert ds[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    name=ds[VAR].attrs["native_temporal_recovery_provenance"]
    assert ds[name].dims==("time","recovery_source_lat","recovery_source_lon")
    assert "recovery_mask" not in ds[VAR].attrs and int(ds[name].sum())==16
    assert backend_report(result,MAX)["destination_area_statistic_verified"] is False
    other=g.copy(deep=True);other.lat_bounds.values[0,1]+=.03;other.lat_bounds.values[1,0]+=.03
    with pytest.raises(ValueError,match="complete nested"):
        actual(replace(c,parameters={"target_grid":other}),a,b)
    blocked=d.assign_attrs(split="holdout")
    with pytest.raises(ValueError,match="Locked scoring"):
        actual(put(c,blocked),a,b)
    with pytest.raises(ValueError,match="cell_mean|areal"):
        actual(c,a,b,op("C","spatial.conservative","B"))
    netcdf(ds,VAR)


def assert_choice(scan,choice,steps):
    from ecodata.desktop.field_workflows import selected_result,verify
    verify(scan,[choice])
    assert choice["field_trial_passed"],choice["field_trials"]
    selected=selected_result(scan,choice)
    report,=selected["original_report"]
    assert report["output_read_back"]
    assert [n["algorithm"] for n in report["executed_graph"]["nodes"]]==steps
    with xr.open_dataset(BytesIO(selected["files"][0][1]),decode_coords="all") as f:
        return f.load(),report


def desktop_case(tmp,raw,variable,steps, geometry=False,resource=None):
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from test_batch021_history_output_directions import graph
    tmp.mkdir()
    raw.to_netcdf(tmp/"weather.nc")
    if geometry:
        name,d=resource
        d=d.assign_attrs(ecodata_resource_role=name,ecodata_resource_provenance="geometry",
                 ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=variable,split="development")
        if d.lat.dims==d.lon.dims:
            d[variable]=xr.DataArray(np.ones(d.lat.size),dims=d.lat.dims,attrs=dict(units="1"))
        else:
            d[variable]=xr.DataArray(np.ones((d.lat.size,d.lon.size)),dims=("lat","lon"),attrs=dict(units="1"))
        d.to_netcdf(tmp/(name+".nc"))
    scan,_=Scanner().scan(tmp)
    ids={};bindings={}
    for i,row in enumerate(scan["rows"],1):
        desired=variable
        for j,column in enumerate(row["fields"],1):
            if column["name"]==desired:
                fid=f"D{i}.F{j}";ids[row["name"]]=fid;bindings[fid]=dict(variable_name=desired)
    protocol=make_field_workflow_protocol(scan,{"fields":[ids["weather.nc"]]},dict(target_unit=raw[variable].attrs["units"]),bindings)
    include_training_resources(scan,protocol,bindings)
    a,b=steps
    g=graph((a[0],a[1],[ids["weather.nc"]],a[3]),b)
    return scan,field_workflow_option(dict(graph=g),dict(id="c9-native-temporal-spatial",field_workflow_protocol=protocol)),ids


def test_actual_desktop_pressure_clip_uses_declared_physical_floor(tmp_path):
    d,c,a,b,p=pm_pressure(0)
    d.pm25.attrs["ecodata_model_output_minimum"]=0.
    scan,choice,_=desktop_case(tmp_path/"pressure",d,"pm25",(a,b))
    z,report=assert_choice(scan,choice,[PRESS,CLIP])
    expected=field(c,a,b)
    np.testing.assert_array_equal(z.pm25,expected.pm25)
    assert z.pressure.item()==p and z.pressure.attrs["units"]=="hPa"
    assert z.pm25.min()==0.
    witness("09-098",DESKTOP_GIVEN_GRAPH=True,APPROVED_PHYSICAL_CONCENTRATION_FLOOR=True,NETCDF=True)


@pytest.mark.parametrize("ident,stage,sink",[("09-089",NEAR,BIL),("09-099",TLINE,POINTS),("10-027",FFILL,MAX)])
def test_desktop_binds_independent_hourly_geometry_and_executes_valid_own_outputs(tmp_path,ident,stage,sink):
    d=native_case(0)
    n=15*24
    d=d.isel(time=0,drop=True).assign_coords(time=xr.DataArray(
        pd.date_range("2025-09-01",periods=n,freq="h").to_numpy(),dims="time",attrs={"timezone":"UTC"}))
    z=d[VAR]
    values=z.values[None,:,:]+np.sin(np.arange(n)[:,None,None]*2*np.pi/24)*1.4+.012*np.arange(n)[:,None,None]
    # There are separate real predictor gaps in the development and later
    # locked application windows. These model samples are not reference truth.
    values[[6,n-17]]=np.nan
    d[VAR]=(("time","lat","lon"),values,dict(z.attrs))
    a,b=op("A",stage),op("B",sink,"A")
    if sink==POINTS:
        role="sample_points";geo=geometry_points(d,0)
    elif sink==MAX:
        role="target_grid"
        dims=tuple(tuple(np.array(d[k]).reshape(2,2).mean(1)) for k in ("lat","lon"))
        geo=bounded(identity_target(dims,"actual independently declared coarse max bins"))
    else:
        role="target_grid"
        dims=tuple(tuple(np.array(d[k])[:3]+.16) for k in ("lat","lon"))
        geo=identity_target(dims,"actual independently declared bilinear axes")
    scan,choice,ids=desktop_case(tmp_path/"hourly",d,VAR,(a,b),geometry=True,resource=(role,geo))
    assert choice["resource_bindings"]=={role:ids[role+".nc"]}
    actual_ds,report=assert_choice(scan,choice,[stage,sink])
    assert report["formal_acceptance"]["lock"]["days"]>=5
    assert report["formal_acceptance"]["score"]["status"]=="not_scored"
    np.testing.assert_array_equal(actual_ds.time,d.time)
    proof=actual_ds[actual_ds[VAR].attrs["native_temporal_recovery_provenance"]]
    assert int(proof.sum())==32 and proof.dims==("time","recovery_source_lat","recovery_source_lon")
    for dim in ("lat","lon"):
        key="recovery_source_"+dim+"_bounds"
        np.testing.assert_array_equal(actual_ds[key],d[dim+"_bounds"])
        clock_key="recovery_source_"+dim
        assert actual_ds[clock_key].encoding.get("bounds")==key or actual_ds[clock_key].attrs.get("bounds")==key
    gap=6
    predicted=(values[gap-1]+values[gap+1])*.5 if stage==TLINE else values[gap-1]
    raw=xr.DataArray(predicted,coords=dict(lat=d.lat,lon=d.lon),dims=("lat","lon"))
    if sink==POINTS:
        target=raw.interp(lat=xr.DataArray(geo.lat.values,dims="point"),lon=xr.DataArray(geo.lon.values,dims="point"))
        assert actual_ds[VAR].attrs["spatial_semantics"]=="point_estimate"
    elif sink==BIL:
        target=raw.interp(lat=geo.lat,lon=geo.lon)
    else:
        target=predicted.reshape(2,2,2,2).max((1,3))
        assert actual_ds[VAR].attrs["spatial_statistic"]=="sample_max"
    np.testing.assert_allclose(actual_ds[VAR].isel(time=gap),target,atol=1e-9,rtol=0)
    witness(ident,DESKTOP_GIVEN_GRAPH=True,GEOMETRY_AUTOMATIC=True,ACTUAL_LOCKED_PREDICTOR_NOT_FIT=True,
            FULL_READBACK_NC=True,REF_ACCURACY_NOT_SCORED=True)
