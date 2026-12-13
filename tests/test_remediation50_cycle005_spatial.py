"""Cycle 5: actual spatial endpoints, complete two-fixture numeric and custody checks."""
from copy import deepcopy
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

from test_batch006_weighted_to_raster import raster
from test_batch021_history_output_directions import graph
from test_batch024_prior_exact_spatial import backend_report
from test_remediation50_cycle001_spatial import (
    VAR, STAMP, COARSE, MID, QUERY, SOURCE, actual, field, context, put, attrs,
    target, areal, witness, rewrite, op, netcdf, IDW, ROLE, independent_idw, REG,
)
from test_remediation50_cycle002_spatial import particulate
from test_remediation50_cycle003_spatial import cubic_source
from test_remediation50_cycle004_spatial import metpy_actual_descriptor, timed_particulate

CUBIC="raster_task.spatial.xarray_cubic"
RASTER_CUBIC="raster_cubic_target_grid"
MEASURED="station.metpy_natural_neighbor"
PCHIP="raster_task.pchip"
NEAREST="spatial.regrid.nearest"
WEIGHTED="fusion.primary_weighted_mean"
CLIP="raster_task.nonnegative"
MEAN="spatial.xarray_mean"
MIN="spatial.xarray_min"
LINEAR="temporal.raster_linear"
RANGE="constraint.declared_range_projection"
SERIES="constraint.series_nonnegative"
ALT=(tuple(np.asarray(QUERY[0])+.026),tuple(np.asarray(QUERY[1])-.023))
CANDIDATES=[("05-025",CUBIC),("05-075",PCHIP),("05-085",MEAN),("05-095",MIN)]


def identity_target(axes, tag, stamp=None):
    return target(axes,stamp).assign_attrs(source_id=tag)


def b_matches_model_estimate(ds,axes,t,var=VAR,*,idw=True):
    f=ds[var]
    np.testing.assert_array_equal(f.lat,axes[0])
    np.testing.assert_array_equal(f.lon,axes[1])
    np.testing.assert_array_equal(f.time,t)
    assert np.isfinite(f).all()
    assert f.attrs["spatial_semantics"] in {"grid_estimate","point_estimate"}
    if idw:
        assert f.attrs["spatial_semantics"]=="grid_estimate"
        assert f.attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT


@pytest.mark.parametrize("original_id,name",CANDIDATES)
def test_registered_distinct_idw_and_typed_same_grid(original_id,name):
    statistic=name in {MEAN,MIN}
    axes=COARSE if statistic else MID
    a,b=op("A",name),op("B",IDW,"A")
    for i,q in enumerate((QUERY,ALT)):
        d=attrs(areal("cell_mean" if statistic else "grid_estimate"))
        d=d if i==0 else rewrite(d,jump=1.29)
        stage=identity_target(axes,"independent A design geometry")
        end=identity_target(q,"independent B survey query",STAMP)
        c=context(d,axes,parameters={"target_grid":stage,ROLE:end})
        p=field(c,a)
        r=actual(c,a,b)
        answer=r.data.dataset
        b_matches_model_estimate(answer,q,STAMP)
        assert backend_report(r,IDW)["boundary_extended_pixels"]==0
        np.testing.assert_allclose(answer[VAR],independent_idw(p,q),rtol=0,atol=1e-10)
        changed=field(put(c,rewrite(d,jump=.9+i*.4)),a,b)
        delta=float(abs(changed[VAR]-answer[VAR]).max());assert delta>.15
        np.testing.assert_array_equal(answer.time_bounds,d.time_bounds)
        netcdf(answer,VAR)
        if i==0:
            if name==CUBIC:
                assert all(not p[axis].attrs.get("bounds") for axis in ("lat","lon"))
            for make,reason in [
                (lambda: end.assign_coords(time=xr.DataArray(STAMP+np.timedelta64(17,"m"),attrs={"timezone":"UTC"})),"UTC differs"),
                (lambda: end.assign_attrs(split="holdout"),"without observations"),
                (lambda: end.assign_attrs(source_id=d.attrs["source_id"]),"without observations"),
                (lambda: end.assign_coords(lat=[*q[0][:-1],axes[0][-1]+.03]),"outside the actual"),
            ]:
                with pytest.raises(ValueError,match=reason):
                    actual(replace(c,parameters={"target_grid":stage,ROLE:make()}),a,b)
            with pytest.raises(DAGError,match="no new information|不增加信息") as skipped:
                actual(replace(c,parameters={"target_grid":stage,ROLE:identity_target(axes,"same exact existing B lattice",STAMP)}),a,b)
            assert skipped.value.details["kind"]=="no_new_information"
        witness(original_id,A_only=delta,variant=i+1,NETCDF=True,whole_graph=True,identity_control=True)


def test_range_projection_then_time_linear_keeps_raw_physical_admission():
    from test_raster_pchip_scoped_interval import hour
    raw=hour(5).drop_vars("time_bounds")
    raw=raw.assign_attrs(source_id="separate valid satellite land-cover model",source_role="simulation")
    raw.time.attrs.pop("bounds",None)
    v=next(iter(raw.data_vars))
    raw=raw.rename({v:"fvc"})
    raw.fvc.data=.5 + .49*(raw.fvc.values-raw.fvc.min().item())/(raw.fvc.max().item()-raw.fvc.min().item())
    raw.fvc.attrs.update(units="1",physical_variable="fractional_vegetation_cover",
                         temporal_semantics="instantaneous",spatial_semantics="grid_estimate",valid_min=0.,valid_max=1.)
    axes=(tuple(raw.lat.values),tuple(raw.lon.values))
    a,b=op("A",RANGE),op("B",LINEAR,"A")
    for i in range(2):
        desired=raw.time.values[[1,2,3]]+np.timedelta64(20+5*i,"m")
        lim=(0.,.79+.055*i)
        c=context(raw,axes,var="fvc",unit="1",parameters={"target_valid_range":lim,
              "raster_target_times":list(map(str,desired))})
        r=actual(c,a,b); answer=r.data.dataset
        clipped=raw.fvc.clip(*lim)
        assert backend_report(r,RANGE)["actual_physical_projected_values"]>0
        expected=clipped.interp(time=desired)
        np.testing.assert_allclose(answer.fvc,expected,rtol=0,atol=1e-12)
        delta0=float(abs(answer.fvc-raw.fvc.interp(time=desired)).max());assert delta0>.02
        change=raw.copy(deep=True);change.fvc.values[1:4,1:3,1:3]-=.11
        delta=float(abs(field(put(c,change),a,b).fvc-answer.fvc).max());assert delta>.06
        netcdf(answer,"fvc")
        bad=raw.copy(deep=True);bad.fvc.values[1,1,1]=1.15
        with pytest.raises(ValidationError,match="物理范围"):
            actual(put(c,bad),a,b)
        witness("05-041",A_only=delta,positive_clipping_effect=delta0,variant=i+1,NETCDF=True,invalid_original_hard_guard=True)


def weighted_models():
    return [raster("unique first genuine model",list(SOURCE[0]),list(SOURCE[1])),
            raster("unique second genuine model",list(SOURCE[0]),list(SOURCE[1]),2.3)]


def test_weighted_model_then_cubic_reads_two_actual_aligned_models():
    for i,q in enumerate((QUERY,ALT)):
        d,e=weighted_models()
        stage=identity_target(q,"independent weighted output surface")
        c=context(d,SOURCE,parameters={RASTER_CUBIC:stage})
        c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(e)))
        a=("A",WEIGHTED,["source:0","source:1"],dict(primary_index=0,primary_share=.72))
        b=op("B",CUBIC,"A")
        upstream=field(c,a)
        np.testing.assert_allclose(upstream[VAR],.72*d[VAR]+.28*e[VAR],rtol=0,atol=1e-10)
        r=actual(c,a,b); ds=r.data.dataset
        b_matches_model_estimate(ds,q,STAMP,idw=False)
        one=context(upstream,q,parameters={RASTER_CUBIC:stage})
        np.testing.assert_allclose(ds[VAR],field(one,op("B",CUBIC))[VAR],rtol=0,atol=1e-10)
        assert backend_report(r,CUBIC)["boundary_extended_pixels"]==0
        deltas=[]
        for which in (0,1):
            changed=[d,e];changed[which]=rewrite(changed[which],jump=2.20+i*.6)
            moved=field(replace(c,sources=tuple(map(EcoDataBundle,changed))),a,b)
            delta=float(abs(moved[VAR]-ds[VAR]).max());assert delta>.4
            deltas.append(delta)
        bad=e.assign_coords(time=xr.DataArray(STAMP+np.timedelta64(30,"m"),attrs={"timezone":"UTC"}))
        with pytest.raises(ValueError,match="UTC|align|time"):
            actual(replace(c,sources=(EcoDataBundle(d),EcoDataBundle(bad))),a,b)
        netcdf(ds,VAR)
        witness("05-062",A_only=deltas[0],independent_second_model_only=deltas[1],variant=i+1,NETCDF=True)


def test_nearest_then_projection_on_exact_model_coordinates():
    a,b=op("A",NEAREST),op("B",CLIP,"A")
    for i,axes in enumerate((MID,QUERY)):
        d=particulate().assign_attrs(source_id="identified physical pollutant forecast PM25")
        d.pm25.attrs.update(spatial_semantics="grid_estimate")
        stage=identity_target(axes,"independent requested actual common output")
        c=context(d,axes,var="pm25",unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":stage})
        p=REG.get(NEAREST).run(c).data.dataset
        z=field(c,a,b)
        assert int((p.pm25<0.).sum())>0 and int((p.pm25>=0.).sum())>0
        np.testing.assert_allclose(p.pm25,d.pm25.sel(lat=list(axes[0]),lon=list(axes[1]),method="nearest"),rtol=0,atol=0)
        np.testing.assert_allclose(z.pm25,np.maximum(p.pm25,0.),rtol=0,atol=0)
        jump=1.27+i*.21
        delta=float(abs(field(put(c,rewrite(d,var="pm25",jump=jump,block=(slice(4,7),slice(4,7)))),a,b).pm25-z.pm25).max())
        assert delta==pytest.approx(jump)
        with pytest.raises(ValueError,match="explicitly nonnegative"):
            actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
        with pytest.raises(ValueError,match="coordinate labels"):
            actual(context(p,SOURCE,var="pm25",unit="ug/m3",more={"nonnegative":True}),op("B",CLIP))
        netcdf(z,"pm25")
        witness("05-066",variant=i+1,A_only=delta,clipped_cells=int((p.pm25<0).sum()),NETCDF=True)


def test_verified_native_timed_projection_then_actual_area_mean_not_station_substitute():
    a,b=op("A",SERIES),op("B",MEAN,"A")
    for i in range(2):
        d=timed_particulate("cell_mean").assign(lat_bounds=particulate().lat_bounds,lon_bounds=particulate().lon_bounds)
        d=d if i==0 else rewrite(d,var="pm25",jump=.71,block=(slice(None),slice(4,8),slice(4,8)))
        actual_axes=COARSE
        if i:
            shift=(27.,11.)
            actual_axes=tuple(tuple(np.asarray(centres)+delta) for centres,delta in zip(COARSE,shift))
            for axis,delta in zip(("lat","lon"),shift):
                ax=d[axis].copy(deep=True)
                d=d.assign_coords({axis:ax.variable+delta})
                d[axis].attrs.update(ax.attrs)
                bound=ax.attrs["bounds"]
                d[bound]=(d[bound].dims,d[bound].values+delta)
            epoch=d.time.copy(deep=True)
            since=np.timedelta64(96,"h")
            d=d.assign_coords(time=xr.DataArray(epoch.values+since,dims=("time",),attrs=epoch.attrs))
            d["time_bounds"]=(d.time_bounds.dims,d.time_bounds.values+since)
            d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2024-02-29"
        t=identity_target(actual_axes,"separate coarse area reporting grid")
        for axis in ("lat","lon"):
            src=d[d[axis].attrs["bounds"]]
            dest=np.column_stack([src.transpose(axis,...).values[::2,0],src.transpose(axis,...).values[1::2,1]])
            t[axis+"_bounds"]=((axis,"bounds"),dest)
            t[axis].attrs["bounds"]=axis+"_bounds"
        c=context(d,actual_axes,var="pm25",unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":t})
        p=field(c,a)
        r=actual(c,a,b);z=r.data.dataset
        native=d.lat_bounds.transpose("lat",...).values
        weights=np.diff(np.sin(np.deg2rad(native)),axis=1)*np.ones((1,8))
        coarse=weights.reshape(4,2,4,2).sum((1,3))
        expected=(np.maximum(0.,d.pm25.values)*weights).reshape(3,4,2,4,2).sum((2,4))/coarse
        np.testing.assert_allclose(z.pm25,expected,rtol=0,atol=1e-10)
        without=(d.pm25.values*weights).reshape(3,4,2,4,2).sum((2,4))/coarse
        assert float(abs(z.pm25-without).max())>.1
        assert z.pm25.attrs["spatial_semantics"]=="cell_mean"
        proof=backend_report(r,MEAN)
        assert proof["destination_area_statistic_verified"] and proof["verified_live_nonnegative_parent"]
        for b_axis in ("lat","lon"):
            np.testing.assert_array_equal(z[t[b_axis].attrs["bounds"]],t[t[b_axis].attrs["bounds"]])
        bad_missing=d.drop_vars("lat_bounds")
        bad_alias=t.assign_attrs(source_id=d.attrs["source_id"])
        bad_hold=t.assign_attrs(split="holdout")
        shifted=t.assign_coords(lon=t.lon.values+.05)
        shifted.lon.attrs.update(t.lon.attrs)
        shifted["lon_bounds"]=t.lon_bounds.variable+.05
        fake=d.copy(deep=True);fake.pm25.attrs["areal_support_status"]=UNVERIFIED_CENTRE_SUPPORT
        for bad_data,bad_target,reason in (
                (bad_missing,t,"physical axis bounds"),(fake,t,"complete actual native modeled UTC"),
                (d,bad_hold,"complete actual native modeled UTC"),
                (d,bad_alias,"complete actual native modeled UTC"),
                (d,shifted,"outside coverage or cuts")):
            bad=replace(put(c,bad_data),parameters={"target_grid":bad_target},
                        target_lat=tuple(bad_target.lat.values),target_lon=tuple(bad_target.lon.values))
            with pytest.raises(ValueError,match=reason):
                actual(bad,a,b)
        delta=float(abs(field(put(c,rewrite(d,var="pm25",jump=1.41,block=(slice(None),slice(4,6),slice(4,6)))),a,b).pm25-z.pm25).max())
        assert delta==pytest.approx(1.41)
        with pytest.raises(ValueError,match="two-dimensional"):
            actual(put(c,d.isel(lat=0,lon=0)),a,b)
        np.testing.assert_array_equal(z.time_bounds,p.time_bounds)
        netcdf(z,"pm25")
        witness("05-097",variant=i+1,A_only=delta,NETCDF=True,genuine_area=True,not_point_broadcast=True)


def measured_setup(i=0):
    grid,mid,later,obs,stage,terminal,t=metpy_actual_descriptor()
    if i:
        later=(tuple(np.asarray(later[0])+.017),tuple(np.asarray(later[1])-.021))
        terminal=identity_target(later,"a distinct new cubic footprint B",t)
        obs=obs.copy(deep=True);obs.loc[[1,3],"value"]+=.83
    c=replace(context(grid,mid,parameters={"target_grid":stage,
              RASTER_CUBIC:terminal,"observation_crs":"EPSG:4326"}),observations=obs)
    return c,grid,mid,later,obs,stage,terminal,t


def test_measured_metpy_then_cubic_only_from_original_hull():
    a,b=op("A",MEASURED),op("B",CUBIC,"A")
    for i in range(2):
        c,grid,mid,later,obs,stage,terminal,t=measured_setup(i)
        p=field(c,a)
        r=actual(c,a,b);ds=r.data.dataset
        b_matches_model_estimate(ds,later,t,idw=False)
        report=backend_report(r,CUBIC)
        assert report["boundary_extended_pixels"]==0
        np.testing.assert_allclose(ds[VAR],p[VAR].interp(lat=list(later[0]),lon=list(later[1]),method="cubic"),
                                   rtol=0,atol=1e-10)
        assert report["live_original_measured_metpy_fit_parent"] and not report["raw_measured_fit_shared_with_cubic"]
        assert ds[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        np.testing.assert_allclose(field(put(c,rewrite(grid,jump=55.,block=(slice(None),slice(None)))),a,b)[VAR],
                                   ds[VAR],rtol=0,atol=0)
        from ecodata.desktop.pair_processing import artifact
        saved,_=artifact(p,"detached-metpy-cubic-source.nc",VAR)
        with xr.open_dataset(BytesIO(saved[1])) as old:
            with pytest.raises(ValueError,match="actual live MetPy parent"):
                actual(replace(put(c,old.load()),observations=None),op("B",CUBIC))
        for bad,reason in (
              (terminal.assign_coords(time=xr.DataArray(t+np.timedelta64(19,"m"),attrs={"timezone":"UTC"})),
               "different verified UTC"),
              (terminal.assign_coords(lat=[*later[0][:-1],mid[0][-1]+.07]),"outside actual upstream"),
              (terminal.assign_attrs(split="holdout"),"geometry-only"),
              (terminal.assign_attrs(source_id=stage.attrs["source_id"]),"independently approved geometry"),
              (terminal.assign_attrs(source_id=obs.attrs["source_id"]),"independently approved geometry"),
              (terminal.assign(payload=(("lat","lon"),np.ones((len(later[0]),len(later[1]))))),"geometry-only")):
            with pytest.raises(ValueError,match=reason):
                actual(replace(c,parameters={**c.parameters,RASTER_CUBIC:bad}),a,b)
        with pytest.raises(ValueError,match="independent terminal geometry"):
            actual(replace(c,parameters={k:v for k,v in c.parameters.items() if k!=RASTER_CUBIC}),a,b)
        held=obs.copy(deep=True);held.loc[0,"split"]="holdout"
        with pytest.raises(ValueError,match="complete actual same-UTC|minimum"):
            actual(replace(c,observations=held),a,b)
        with pytest.raises(DAGError,match="no new information") as identity:
            same=identity_target(mid,"independent but coincident evaluation lattice",t)
            actual(replace(c,parameters={**c.parameters,RASTER_CUBIC:same}),a,b)
        assert identity.value.details["kind"]=="no_new_information"
        modified=obs.copy(deep=True);modified.loc[1:3,"value"]+=1.72
        new=field(replace(c,observations=modified),a,b)
        delta=float(abs(new[VAR]-ds[VAR]).max());assert delta>.5
        delta_a=float(abs(field(replace(c,observations=modified),a)[VAR]-p[VAR]).max());assert delta_a>.5
        netcdf(ds,VAR)
        witness("05-072",variant=i+1,A_only=delta,original_station_effect_on_A=delta_a,NETCDF=True,
                new_custody_and_geometry_checked=True)


@pytest.mark.parametrize("original_id,algorithm",CANDIDATES)
def test_ordinary_desktop_selects_two_approved_stage_geometries(tmp_path, original_id,algorithm):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    statistic=algorithm in {MEAN,MIN}
    d=cubic_source("cell_mean" if statistic else "grid_estimate")
    axes=COARSE if statistic else MID
    variants=[("original",d),("upstream",rewrite(d)),("payload",d)]
    if original_id=="05-025":
        variants.extend((("wrong-clock",d),("out-domain",d),("alias",d)))
    results=[]
    for key,source in variants:
        path=tmp_path/key;path.mkdir()
        source.to_netcdf(path/"model.nc")
        query=((*QUERY[0][:-1],axes[0][-1]+.09),QUERY[1]) if key=="out-domain" else QUERY
        for role,new in (("target_grid",axes),(ROLE,query)):
            clock=STAMP+np.timedelta64(29,"m") if key=="wrong-clock" and role==ROLE else STAMP
            identity="independent surveyed geometry "+role
            if key=="alias" and role==ROLE:
                identity="independent surveyed geometry target_grid"
            declared=target(new,clock).assign_attrs(
                source_id=identity,ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            payload=np.full((len(new[0]),len(new[1])),80.4 if key=="payload" else 1.)
            declared["geometry_payload"]=xr.DataArray(payload,dims=("lat","lon"),attrs={"units":"1"})
            declared.to_netcdf(path/(role+".nc"))
        inv,_=Scanner().scan(path)
        fields={};approved={}
        for i,row in enumerate(inv["rows"],1):
            v=VAR if row["name"]=="model.nc" else "geometry_payload"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==v:
                    fields[row["name"]]=idx=f"D{i}.F{j}"
                    approved[idx]=dict(variable_name=v)
        protocol=make_field_workflow_protocol(inv,{"fields":[fields["model.nc"]]},dict(target_unit="K"),approved)
        include_training_resources(inv,protocol,approved)
        g=graph(op("A",algorithm,fields["model.nc"]),op("B",IDW,"A"))
        request=dict(id="ordinary-two-cohort-spatial-test",field_workflow_protocol=protocol)
        suggestion=field_workflow_option(dict(graph=g),request)
        assert suggestion["resource_bindings"]=={"target_grid":fields["target_grid.nc"],ROLE:fields[ROLE+".nc"]}
        if key=="original":
            copied=deepcopy(protocol)
            duplicate=deepcopy(next(item for item in copied["sources"] if item.get("resource_role")==ROLE))
            duplicate.update(id=f"source:{len(copied['sources'])}",field_id="D99.F1")
            copied["sources"].append(duplicate);copied["source_count"]+=1
            with pytest.raises(ValueError,match="More than one"):
                field_workflow_option(dict(graph=g),dict(request,field_workflow_protocol=copied))
        verify(inv,[suggestion])
        if key in {"wrong-clock","out-domain","alias"}:
            messages={"wrong-clock":"UTC differs","out-domain":"outside the actual model","alias":"without observations"}
            assert not suggestion["field_trial_passed"] and messages[key] in str(suggestion["field_trials"])
            continue
        assert suggestion["field_trial_passed"],suggestion["field_trials"]
        result=selected_result(inv,suggestion)
        item,=result["original_report"]
        assert item["output_read_back"]
        assert [x["algorithm"] for x in item["executed_graph"]["nodes"]]==[algorithm,IDW]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as restored:
            b_matches_model_estimate(restored,QUERY,STAMP)
            np.testing.assert_array_equal(restored.time_bounds,d.time_bounds)
            results.append(restored[VAR].values.copy())
    np.testing.assert_array_equal(results[0],results[2])
    delta=float(np.max(abs(results[0]-results[1])));assert delta>.3
    witness(original_id,desktop_A_only=delta,ordinary_development_path=True,
            exact_approved_graph=True,NETCDF=True,geometry_payload_inert=True)
