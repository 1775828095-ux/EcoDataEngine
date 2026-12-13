"""C6 spatial: complete alternative physical support, actual selected native edges."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Transformer

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

from test_batch024_prior_exact_spatial import backend_report
from test_batch035_median_gp_quality_time import known_day
from test_remediation50_cycle001_spatial import (
    VAR, STAMP, COARSE, MID, QUERY, SOURCE, actual, field, context, put, attrs,
    target, areal, witness, rewrite, op, netcdf, IDW, ROLE, independent_idw,
)
from test_remediation50_cycle004_spatial import timed_particulate
from test_remediation50_cycle005_spatial import identity_target, ALT

XCLIM="temporal.xclim_statistics"
LINEAR="baseline.temporal_linear"
POINT_GRID="bridge.points_to_grid"
BILINEAR="spatial.bilinear"
REPROJ="bridge.reproject_crs"
SELECT="bridge.select_time"
MEAN="spatial.xarray_mean"
MIN="spatial.xarray_min"
CONSERVE="spatial.conservative"
REGRID_CONSERVE="spatial.regrid.conservative"
REGRID_BILINEAR="spatial.regrid.bilinear"
NONNEGATIVE="constraint.series_nonnegative"
NEAREST="baseline.temporal_nearest"
KNN="baseline.temporal_calendar_knn"
OPTS=dict(target_frequency="3D",statistic="mean",temporal_semantics="interval_mean",ape_complete_periods=True)


def two_alternative_daily(i):
    d=known_day("2024-06-08" if i==0 else "2025-02-17",9).rename({"t":VAR})
    d.attrs.update(source_id=f"independent original daily model scenario {i}",crs="EPSG:4326")
    d[VAR].attrs.update(spatial_semantics="grid_estimate",temporal_semantics="interval_mean")
    return d


@pytest.mark.parametrize("rid,producer",[("06-081",REPROJ),("07-001",BILINEAR)])
def test_live_spatial_preprocessing_then_xclim_daily_native_frames(rid,producer):
    for i in range(2):
        d=two_alternative_daily(i)
        if producer==REPROJ:
            axes=(tuple(d.lat.values),tuple(d.lon.values))
            a=op("A",producer,target_crs="EPSG:3857" if i==0 else "EPSG:32649",resampling="bilinear")
        else:
            axes=tuple(tuple(v[:-1]+np.diff(v)*(.26+i*.17)) for v in (d.lat.values,d.lon.values))
            a=op("A",producer)
        c=context(d,axes)
        b=op("B",XCLIM,"A",**OPTS)
        p=field(c,a); r=actual(c,a,b); ds=r.data.dataset
        np.testing.assert_array_equal(p.time_bounds,d.time_bounds)
        if producer==REPROJ:
            matrix=Transformer.from_crs(p.attrs["crs"],"EPSG:4326",always_xy=True)
            xx,yy=np.meshgrid(p.x.values,p.y.values); longitude,latitude=matrix.transform(xx,yy)
            ys=np.argmin(abs(latitude[:,:,None]-d.lat.values[None,None,:]),axis=2)
            xs=np.argmin(abs(longitude[:,:,None]-d.lon.values[None,None,:]),axis=2)
            preprojected_nearest=d[VAR].values[:,ys,xs]
            bypass=p.copy(deep=True);bypass[VAR].values[:]=preprojected_nearest
            copy_only=field(context(bypass,(None,None)),op("B",XCLIM,**OPTS))
            value_effect=float(abs(p[VAR].values-preprojected_nearest).max())
            downstream_effect=float(abs(ds[VAR]-copy_only[VAR]).max())
            assert min(value_effect,downstream_effect)>.035
            # The numerical warp produces samples that are not present at any
            # source centre at the same instant; changing only CRS text cannot
            # pass this test. Compare actual interior queries to an independent
            # bilinear interpolator after transforming the output centres back.
            new_values=np.min(abs(p[VAR].values[0,:,:,None]-d[VAR].values[0].ravel()),axis=-1)
            assert int((new_values>1.e-6).sum())>=3
            from scipy.interpolate import RegularGridInterpolator
            interp=RegularGridInterpolator((d.lat.values,d.lon.values),d[VAR].values[0],bounds_error=False)
            expected=interp((latitude,longitude))
            used=np.isfinite(expected)
            assert used.sum()>=3
            np.testing.assert_allclose(p[VAR].values[0][used],expected[used],rtol=0,atol=.12)
            assert p.attrs["crs"]!=d.attrs["crs"] and ds[VAR].dims==("time","y","x")
        else:
            assert ds[VAR].dims==("time","lat","lon")
            direct=d[VAR].interp(lat=list(axes[0]),lon=list(axes[1]))
            np.testing.assert_allclose(p[VAR],direct,rtol=0,atol=1e-10)
            nearest=d[VAR].sel(lat=list(axes[0]),lon=list(axes[1]),method="nearest").values
            value_effect=float(abs(p[VAR].values-nearest).max())
            downstream_effect=float(abs(ds[VAR].values-nearest.reshape((3,3,*p[VAR].shape[1:])).mean(axis=1)).max())
            assert min(value_effect,downstream_effect)>.035
        truth=p[VAR].values.reshape((3,3,*p[VAR].shape[1:])).mean(axis=1)
        np.testing.assert_allclose(ds[VAR],truth,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(ds.time_bounds,np.column_stack((d.time.values[::3],d.time.values[::3]+np.timedelta64(3,"D"))))
        changed=rewrite(d,jump=2.72,block=(slice(0,3),slice(2,4),slice(2,4)))
        new=field(put(c,changed),a,b)
        delta=float(abs(new[VAR]-ds[VAR]).max());assert delta>.3
        np.testing.assert_allclose(new[VAR][1:],ds[VAR][1:],rtol=0,atol=1e-10)
        incomplete=d.isel(time=[0,1,2,3,5,6,7,8])
        with pytest.raises(ValueError,match="daily|contiguous"):
            actual(put(c,incomplete),a,b)
        netcdf(ds,VAR)
        witness(rid,variant=i+1,A_only=delta,actual_new_geometry=True,NETCDF=True,known_full_days=9,
                numerical_A_vs_copy_only=value_effect,B_vs_copy_only_input=downstream_effect)


def test_time_selection_limits_the_complete_statistic_but_does_not_modify_A_values():
    for i in range(2):
        year=2024 if i==0 else 2025
        d=known_day(f"{year}-01-29",37).rename({"t":VAR})
        d[VAR].attrs.update(spatial_semantics="grid_estimate",temporal_semantics="interval_mean")
        members=pd.date_range(f"{year}-02-01",pd.Timestamp(f"{year}-03-01")-pd.Timedelta(days=1),freq="D").values
        selection=op("A",SELECT,timestamps=list(map(str,members)))
        b=op("B",XCLIM,"A",**dict(OPTS,target_frequency="MS"))
        c=context(d,(tuple(d.lat.values),tuple(d.lon.values)))
        a=field(c,selection); out=field(c,selection,b)
        exact=d.sel(time=members)
        xr.testing.assert_identical(a,exact)
        np.testing.assert_allclose(out[VAR].values[0],exact[VAR].mean("time"),rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds,np.asarray([[members[0],members[-1]+np.timedelta64(1,"D")]]))
        assert np.all(out.contributing_sample_count==len(members))
        masked=rewrite(d,jump=65,block=(slice(0,2),slice(None),slice(None)))
        imm=field(put(c,masked),selection,b)
        np.testing.assert_array_equal(imm[VAR],out[VAR])
        changed=d.copy(deep=True); changed[VAR].loc[dict(time=members[7])]+=1.36
        delta=float(abs(field(put(c,changed),selection,b)[VAR]-out[VAR]).max())
        assert delta==pytest.approx(1.36/len(members))
        incomplete=op("A",SELECT,timestamps=list(map(str,members[1:])))
        with pytest.raises(ValueError,match="complete|Incomplete|完整|do not cover every requested period"):
            actual(c,incomplete,b)
        wrong=op("A",SELECT,timestamps=[str(members[0]+np.timedelta64(20,"m"))])
        with pytest.raises(ValueError,match="cannot fill missing"):
            actual(c,wrong,b)
        netcdf(out,VAR)
        witness("07-011",variant=i+1,known_full_days=len(members),NETCDF=True,
                time_selection_only_not_a_numeric_transform=True,retained_value_delta=delta)


def timed_point(start,num,identity, *, mean=True):
    ts=pd.date_range(start,periods=num,freq="D" if mean else "h").values
    n=np.arange(num)
    data=286.+.041*n+.63*np.sin(n/11.)
    ds=xr.Dataset({VAR:("time",data,dict(units="K",physical_variable="air_temperature",spatial_semantics="point",
                       physical_definition="measured hourly air temperature from one original site" if not mean
                       else "measured daily air temperature from one original site",data_kind="continuous",
                       temporal_semantics="interval_mean"))},
       coords=dict(time=ts,lat=31.46,lon=-104.65),
       attrs=dict(crs="EPSG:4326",source_id=identity,source_role="measured",time_basis="UTC",
                  station_id="one-original-surveyed-C6-site",split="train"))
    elapsed=np.timedelta64(1,"D" if mean else "h")
    ds["time_bounds"]=(("time","bound"),np.column_stack([ts,ts+elapsed]))
    ds.time.attrs.update(timezone="UTC",bounds="time_bounds")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2018-01-01"
    return ds


def test_xclim_calendar_labels_arent_instantaneous_B_without_extra_data():
    for i,(day,n,counts) in enumerate((("2024-02-01",90,[29,31,30]),("2025-02-01",89,[28,31,30]))):
        d=timed_point(day,n,"true long daily station source")
        c=context(d,(None,None))
        a=op("A",XCLIM,**dict(OPTS,target_frequency="MS"))
        b=op("B",LINEAR,"A")
        p=field(c,a)
        np.testing.assert_allclose(p[VAR],d[VAR].resample(time="MS").mean(),rtol=0,atol=1e-10)
        np.testing.assert_array_equal(np.diff(p.time_bounds,axis=1).ravel(),np.asarray(counts).astype("timedelta64[D]"))
        with pytest.raises(DAGError,match="already contain") as redundant:
            actual(c,a,b)
        assert redundant.value.details["kind"]=="no_new_information"
        assert redundant.value.details["no_operation"]["executed"] is False
        fake=op("B",LINEAR,"A",raster_successor_target_timestamps=[str(p.time.values[0]+np.timedelta64(15,"D"))])
        with pytest.raises(ValueError,match="cannot be interpolated to another timestamp"):
            actual(c,a,fake)
        held=field(c,a,op("T",SELECT,"A",timestamps=[str(p.time.values[1])]))
        np.testing.assert_array_equal(held.time_bounds,p.time_bounds.isel(time=[1]))
        netcdf(p,VAR)
        witness("06-056",variant=i+1,known_month_D=counts,NETCDF=True,typed_no_op=True,
                refuses_new_requested_timestamp=True)


def test_minima_remain_invalid_conservative_areal_inputs():
    for i,off in enumerate((0.,.045)):
        d=attrs(areal())
        coarse=COARSE
        c=context(d,coarse,parameters={"target_grid":identity_target(coarse,"intermediate native spatial bins")})
        b=op("B",CONSERVE,"A")
        a=op("A",MIN)
        p=field(c,a)
        assert p[VAR].attrs["spatial_semantics"]=="cell_min"
        np.testing.assert_allclose(p[VAR],d[VAR].values.reshape(4,2,4,2).min((1,3)),rtol=0,atol=1e-12)
        perturb=rewrite(d,jump=3.2+off,block=(slice(2,4),slice(2,4)))
        delta=float(abs(field(put(c,perturb),a)[VAR]-p[VAR]).max())
        assert delta==pytest.approx(3.2+off)
        with pytest.raises(ValueError,match="cell_mean or flux"):
            actual(c,a,b)
        alt=field(c,op("B",CONSERVE))
        native=d.lat_bounds.values
        weights=np.diff(np.sin(np.deg2rad(native)),axis=1)*np.ones((1,8))
        denominator=weights.reshape(4,2,4,2).sum((1,3))
        weighted=(d[VAR].values*weights).reshape(4,2,4,2).sum((1,3))/denominator
        np.testing.assert_allclose(alt[VAR],weighted,rtol=0,atol=1e-10)
        netcdf(p,VAR);netcdf(alt,VAR)
        witness("07-012",variant=i+1,true_independent_B_control=True,A_changed=delta,NETCDF=True,no_false_area=True)


def test_actual_conservative_cells_feed_idw_only_on_different_centres():
    a,b=op("A",REGRID_CONSERVE),op("B",IDW,"A")
    for i,q in enumerate((QUERY,ALT)):
        d=attrs(areal())
        g=identity_target(COARSE,"independent conservative actual A lattice")
        for axis in ("lat","lon"):
            v=d[axis+"_bounds"].values
            g[axis+"_bounds"]=((axis,"bounds"),np.column_stack([v[::2,0],v[1::2,1]]))
            g[axis].attrs["bounds"]=axis+"_bounds"
        end=identity_target(q,"independently named actual B sample query",STAMP)
        c=context(d,COARSE,parameters={"target_grid":g,ROLE:end})
        p=field(c,a)
        assert p[VAR].attrs["spatial_semantics"]=="cell_mean"
        out=field(c,a,b)
        np.testing.assert_allclose(out[VAR],independent_idw(p,q),rtol=0,atol=1e-10)
        assert out[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        delta=float(abs(field(put(c,rewrite(d,jump=2+i*.31)),a,b)[VAR]-out[VAR]).max())
        assert delta>.2
        for altered,why in ((end.assign_attrs(split="holdout"),"without observations"),
                             (end.assign_attrs(source_id=g.attrs["source_id"]),"without observations"),
                             (identity_target(q,"different clock",STAMP+np.timedelta64(9,"m")),"UTC differs")):
            with pytest.raises(ValueError,match=why):
                actual(replace(c,parameters={"target_grid":g,ROLE:altered}),a,b)
        same=identity_target(COARSE,"independent identical centres",STAMP)
        with pytest.raises(DAGError,match="不增加信息") as skipped:
            actual(replace(c,parameters={"target_grid":g,ROLE:same}),a,b)
        assert skipped.value.details["kind"]=="no_new_information"
        netcdf(p,VAR);netcdf(out,VAR)
        witness("07-015",variant=i+1,actual_cell_mean_parent=True,A_only=delta,NETCDF=True,same_grid_noop=True)


def test_true_timed_grids_nonnegative_then_bilinear_without_broadcasting_station():
    for i,tgt in enumerate((MID,QUERY)):
        d=timed_particulate("cell_mean")
        axes=d.assign(lat_bounds=d.lat_bounds.isel(time=0),lon_bounds=d.lon_bounds.isel(time=0))
        axes.attrs["source_id"]="actual-independent-pollutant-cube"
        c=context(axes,tgt,var="pm25",unit="ug/m3",more={"nonnegative":True},
                  parameters={"target_grid":identity_target(tgt,"new surveyed grid centres")})
        a,b=op("A",NONNEGATIVE),op("B",REGRID_BILINEAR,"A")
        p=field(c,a); ds=field(c,a,b)
        exact=p.pm25.interp(lat=list(tgt[0]),lon=list(tgt[1]))
        np.testing.assert_allclose(ds.pm25,exact,rtol=0,atol=1e-10)
        assert float(abs(ds.pm25-axes.pm25.interp(lat=list(tgt[0]),lon=list(tgt[1]))).max())>.15
        assert ds.pm25.attrs["spatial_semantics"]=="grid_estimate"
        np.testing.assert_array_equal(ds.time_bounds,axes.time_bounds)
        change=rewrite(axes,var="pm25",jump=1.72+i*.28,block=(slice(None),slice(4,7),slice(4,7)))
        delta=float(abs(field(put(c,change),a,b).pm25-ds.pm25).max());assert delta>.4
        with pytest.raises(ValueError,match="grid|lat"):
            actual(put(c,axes.isel(lat=0,lon=0)),a,b)
        with pytest.raises(ValueError,match="nonnegative"):
            actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
        netcdf(ds,"pm25")
        witness("07-017",variant=i+1,A_only=delta,NETCDF=True,original_timed_native_planes=3,point_not_promoted=True)


def point_frame(hour, *, delta=0.):
    y=np.asarray([31.0,31.0,33.0,33.0,31.87])
    x=np.asarray([-106.0,-104.0,-106.0,-104.0,-105.03])
    values=282+2*(y-31)+1.1*(x+106)
    values[-1]+=delta
    return xr.Dataset({VAR:("point",values,dict(units="K",physical_variable="air_temperature",spatial_semantics="point",
              temporal_semantics="instantaneous",data_kind="continuous"))},coords=dict(
              time=xr.DataArray(hour,attrs={"timezone":"UTC"}),lat=("point",y),lon=("point",x)),
              attrs=dict(crs="EPSG:4326",source_id="independent original point thermometers",source_role="measured",time_basis="UTC",split="train"))


def test_points_gridding_and_centre_sample_mean_keep_no_false_measurement():
    for i in range(2):
        t=STAMP+np.timedelta64(9*i,"h")
        raw=point_frame(t)
        fine=SOURCE if i==0 else tuple(tuple(np.asarray(x)+.02) for x in SOURCE)
        coarse=COARSE if i==0 else tuple(tuple(np.asarray(x)+.02) for x in COARSE)
        geometry=identity_target(coarse,"verified separate coarser centre bins")
        c=context(raw,fine,parameters={"target_grid":geometry})
        a,b=op("A",POINT_GRID,method="linear"),op("B",MEAN,"A")
        p=field(c,a)
        r=actual(c,a,b)
        out=r.data.dataset
        expected=282+2*(p.lat.values[:,None]-31)+1.1*(p.lon.values[None,:]+106)
        np.testing.assert_allclose(p[VAR],expected,rtol=0,atol=1e-10)
        np.testing.assert_allclose(out[VAR],expected.reshape(4,2,4,2).mean((1,3)),rtol=0,atol=1e-10)
        moved=field(put(c,point_frame(t,delta=2.37)),a,b)
        delta=float(abs(moved[VAR]-out[VAR]).max());assert delta>.3
        assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
        assert out[VAR].attrs["source_role"]==out.attrs["source_role"]=="model_estimate"
        assert out[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        assert backend_report(r,POINT_GRID)["point_gridding_centre_values_not_measured_cells"]
        assert backend_report(r,MEAN)["verified_actual_point_grid_centre_mean"]
        for dest,reason in (
            (identity_target(coarse,"wrong epoch",t+np.timedelta64(1,"h")),"different verified UTC"),
            (identity_target(coarse,raw.attrs["source_id"]),"independent non-protected"),
            (geometry.assign_attrs(split="holdout"),"geometry-only"),
            (identity_target(((*coarse[0][:-1],fine[0][-1]+.03),coarse[1]),"outside true bins"),"inside the actual"),
        ):
            with pytest.raises(ValueError,match=reason):
                actual(replace(c,parameters={"target_grid":dest}),a,b)
        with pytest.raises(ValueError,match="complete UTC point gridding|outside the actual measured hull"):
            actual(replace(c,target_lat=(*fine[0][:-1],34.)),a,b)
        unsafe=op("A",POINT_GRID,method="nearest")
        with pytest.raises(ValueError,match="complete UTC point gridding"):
            actual(c,unsafe,b)
        request=replace(c,model_constraints={**c.model_constraints,"target_spatial_semantics":"cell_mean"})
        with pytest.raises(ValueError,match="not a true area"):
            actual(request,a,b)
        with pytest.raises(DAGError,match="no new information") as no:
            actual(replace(c,parameters={"target_grid":identity_target(fine,"independent identical sample bins")}),a,b)
        assert no.value.details["kind"]=="no_new_information"
        with pytest.raises(ValueError,match="cell_mean or flux"):
            actual(context(out,coarse),op("B",CONSERVE))
        np.testing.assert_array_equal(out.time,t)
        netcdf(out,VAR)
        witness("06-047",variant=i+1,A_only=delta,NETCDF=True,
                true_point_origin_and_actual_fine_grid=True,provenance=out.attrs.get("source_role"))


def history_context(start,prev_start):
    from ecodata.algorithms.station_series import station_target_from_dataset
    app=timed_point(start,48,"actual independent station application",mean=False)
    history=timed_point(prev_start,240,"actual independent station historical fit",mean=False)
    history[VAR].values[:]=277.+.1*np.arange(len(history.time))+.2*np.sin(np.arange(len(history.time))*.3)
    app[VAR].values[[7,*range(20,29)]]=np.nan
    params={"allow_training":True,"verified_station_target":station_target_from_dataset(history,VAR),
            "prior_resources":{"training_reference":history}}
    return app,history,context(app,(None,None),parameters=params)


def test_ordinary_nearest_exhausts_actual_hourly_gaps_and_knn_correctly_skips():
    for i,day in enumerate(("2025-06-02","2025-07-09")):
        app,history,c=history_context(day,"2025-01-01" if not i else "2025-02-04")
        a,b=op("A",NEAREST),op("B",KNN,"A")
        p=field(c,a)
        assert np.isfinite(p[VAR]).all()
        assert int(p[p[VAR].attrs["recovery_mask"]].sum())==10
        with pytest.raises(DAGError,match="没有缺口") as skipped:
            actual(c,a,b)
        assert skipped.value.details["kind"]=="no_new_information"
        default_b=field(c,op("B",KNN))
        assert np.isfinite(default_b[VAR]).all() and abs(default_b[VAR].values[23]-p[VAR].values[23])>1
        bad=history.assign_attrs(split="holdout")
        with pytest.raises(ValueError,match="training|历史|holdout|train|历史校准|Protected evaluation"):
            actual(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":bad}}),a,b)
        netcdf(p,VAR);netcdf(default_b,VAR)
        witness("07-027",variant=i+1,unbounded_nearest_fills_all=True,independent_KNN_B_control=True,
                native_hourly_intervals=True,NETCDF=True)


def test_desktop_auto_binds_two_geometries_for_true_modern_conservative_then_idw(tmp_path):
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
        for role,axes in (("target_grid",coarse),(ROLE,query)):
            # A real declared footprint stays separate from the model values.
            file=target(axes,STAMP).assign_attrs(
                source_id="original-conservative-geometry-"+role,ecodata_resource_role=role,
                ecodata_resource_provenance="geometry",ecodata_resource_for=d.attrs["source_id"],
                ecodata_resource_variable=VAR,split="development")
            file["footprint"]=xr.DataArray(np.ones((len(axes[0]),len(axes[1]))),dims=("lat","lon"),
                                          attrs={"units":"1"})
            if role=="target_grid":
                for axis in ("lat","lon"):
                    v=raw[axis+"_bounds"].values[:6]
                    file[axis+"_bounds"]=((axis,"bounds"),np.column_stack([v[::2,0],v[1::2,1]]))
                    file[axis].attrs["bounds"]=axis+"_bounds"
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
        g=graph(op("A",REGRID_CONSERVE,ids["weather.nc"]),op("B",IDW,"A"))
        row=field_workflow_option(dict(graph=g),dict(id="automatic-original-spherical-grid-idw",
                                                   field_workflow_protocol=protocol))
        assert row["resource_bindings"]=={"target_grid":ids["target_grid.nc"],ROLE:ids[ROLE+".nc"]}
        assert {entry["role"] for entry in row["automatic_connections"]}=={"target_grid",ROLE}
        verify(scan,[row])
        assert row["field_trial_passed"],row["field_trials"]
        result=selected_result(scan,row)
        checked_product,=result["original_report"]
        assert checked_product["output_read_back"]
        assert [node["algorithm"] for node in checked_product["executed_graph"]["nodes"]]==[REGRID_CONSERVE,IDW]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as got:
            np.testing.assert_array_equal(got.lat,query[0])
            np.testing.assert_array_equal(got.lon,query[1])
            np.testing.assert_array_equal(got.time,STAMP)
            np.testing.assert_array_equal(got.time_bounds,raw.time_bounds)
            assert got[VAR].attrs["source_role"]=="model_estimate" and got[VAR].attrs["spatial_semantics"]=="grid_estimate"
            assert np.isfinite(got[VAR]).all()
            out.append(got[VAR].values.copy())
    delta=float(np.max(np.abs(out[0]-out[1])));assert delta>.2
    witness("07-015",new_desktop_given_graph=True,A_only=delta,NETCDF=True,bound_resources=2)


@pytest.mark.parametrize("case", ["held_row", "one_donor", "no_donor"])
def test_bounded_hourly_nearest_preflight_rejects_unusable_donors(case):
    from ecodata.algorithms.bounded_hourly_station_nearest import RADIUS
    from ecodata.algorithms.temporal_reconstruction_dag import TemporalBaseline

    app, _, c = history_context("2025-06-02", "2025-01-01")
    if case == "held_row":
        labels = ["train"] * app.sizes["time"]
        labels[6] = "validation_reference"
        app["data_role"] = ("time", labels)
    else:
        app[VAR].values[:] = np.nan
        if case == "one_donor":
            app[VAR].values[0] = 278.0
    c = replace(put(c, app), parameters={**c.parameters, RADIUS: 1})
    plugin = TemporalBaseline("nearest")
    assert not plugin.compatibility(c).eligible
    with pytest.raises(DAGError, match="protected|donor"):
        plugin.run(c)


def test_bounded_nearest_then_historical_knn_fills_disjoint_gaps_without_application_training():
    from ecodata.algorithms.bounded_hourly_station_nearest import RADIUS

    for i,(day,max_hours) in enumerate((("2025-06-02",1),("2025-07-09",2))):
        app,history,c=history_context(day,"2025-01-01" if not i else "2025-02-04")
        a,b=op("A",NEAREST,**{RADIUS:max_hours}),op("B",KNN,"A")
        r=actual(c,a,b)
        out=r.data.dataset
        original=app[VAR].values
        indices=np.flatnonzero(np.isnan(original));known=np.flatnonzero(np.isfinite(original))
        distances=abs(indices[:,None]-known[None,:])
        closest=distances.argmin(axis=1)
        retained=distances.min(axis=1)<=max_hours
        short=indices[retained]; wide=indices[~retained]
        expected=original.copy()
        expected[short]=original[known[closest[retained]]]
        single=field(c,op("B",KNN))  # Actual independent B-only fit with the same earlier evidence.
        expected[wide]=single[VAR].values[wide]
        np.testing.assert_allclose(out[VAR],expected,rtol=0,atol=1.e-10)
        log1,log2=backend_report(r,NEAREST),backend_report(r,KNN)
        assert log1["eligible_actual_donor_gaps"]==len(short) and log1["retained_outside_donor_radius"]==len(wide)
        assert log2["filled"]==len(wide)
        mask=out[VAR].attrs["recovery_mask"]
        np.testing.assert_array_equal(np.flatnonzero(out[mask].values),indices)
        new_app=app.copy(deep=True);new_app[VAR].values[6]+=.9
        u=field(put(c,new_app),a,b)
        dif=u[VAR].values-out[VAR].values
        assert np.flatnonzero(abs(dif)>1e-9).tolist()==[6,7]
        np.testing.assert_allclose(dif[wide],0,rtol=0,atol=0)
        new_prior=history.copy(deep=True);new_prior[VAR].values+=.52
        v=field(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":new_prior}}),a,b)
        expected=np.zeros(len(original));expected[wide]=.52
        np.testing.assert_allclose(v[VAR].values-out[VAR].values,expected,rtol=0,atol=1e-10)
        no_clock=app.copy(deep=True);no_clock.time.attrs["timezone"]="China Standard Time"
        with pytest.raises(ValueError,match="UTC|clock"):
            actual(put(c,no_clock),a,b)
        hold=history.assign_attrs(split="holdout")
        with pytest.raises(ValueError,match="Protected evaluation"):
            actual(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":hold}}),a,b)
        overlap=history.assign_coords(time=history.time+np.timedelta64(190,"D"))
        overlap.time.attrs.update(history.time.attrs)
        overlap["time_bounds"]=(history.time_bounds.dims,history.time_bounds.values+np.timedelta64(190,"D"))
        with pytest.raises(ValueError,match="precede|overlap|prior|历史|before|strictly earlier"):
            actual(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":overlap}}),a,b)
        np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
        netcdf(out,VAR)
        witness("07-027",variant=i+1,NETCDF=True,partial_complementary_not_numeric_connectivity=True,
                A_only_retained_repairs=float(dif[7]),A_only_at_B_owned_gaps=0.,
                B_earlier_history_effect=.52,bounded_nearest_slots=len(short),only_KNN_slots=len(wide))
