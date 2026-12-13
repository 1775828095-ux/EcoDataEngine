"""Exact C4 native station calibration and independently modeled fallback routes."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,run
from test_batch035_two_source_verified_visible_time import fixture as visible_fixture
from test_remediation50_cycle003_series import read_artifact, station_desktop, reopen_desktop
from test_remediation50_cycle003_spatial_affine import case as spatial_fixture, V, AFFINE, persisted
from ecodata.io.structures import table_dataset


OPS={"04-035":"raster_task.nonnegative","04-065":"bridge.points_to_grid",
     "04-070":"raster_task.fusion.idw","04-075":"fusion.primary_weighted_mean",
     "04-100":"constraint.declared_range_projection","05-005":"spatial.regrid.nearest"}
F="fusion.series_missing_fallback"
MOD="fusion.visible_anchor_residual"

def emit(i,**data):print("REM50C4 "+json.dumps(dict(original_id=i,**data),sort_keys=True))

def fields(c,d):
    g=xr.Dataset(coords=dict(lat=d.lat,lon=d.lon),attrs=dict(crs="EPSG:4326",source_id="checked-original-geometry"))
    return replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),parameters={**c.parameters,"target_grid":g})

def setup(i,alt):
    c,raw,g,obs,held=spatial_fixture("fallback-test",alt=alt)
    raw[V].attrs.update(spatial_support_basis="instantaneous native modeled grid centres")
    params=dict(c.parameters)
    a=["source:0"];options={};extra=[]
    site=(1,1)
    if i=="04-065":
        yy,xx=np.meshgrid(raw.lat.values,raw.lon.values,indexing="ij")
        raw=xr.Dataset({V:("point",raw[V].values.ravel(),{**raw[V].attrs,"spatial_semantics":"point_estimate"})},
            coords=dict(lat=("point",yy.ravel()),lon=("point",xx.ravel()),time=raw.time),attrs=dict(raw.attrs))
        site=(9,)
        options["method"]="linear"
    if i=="05-005":
        site=(2,2)  # actual nearest source chosen by the authorized native grid
    if i in ("04-035","04-100","04-075"):
        c=fields(c,raw);params=dict(c.parameters)
    if i=="04-075":
        p=raw.copy(deep=True);p.attrs["source_id"]="second separate aligned native simulation"
        yy,xx=np.indices(raw[V].shape)
        p[V].values[:]+=.09*yy**2-.047*xx**2+.12*np.sin(yy+xx)
        a+=["source:1"];extra=[p];options=dict(primary_index=0,primary_share=.68)
    if i in ("04-035","04-100"):
        if i=="04-035":
            units, var = "ug m-3","mass_concentration_of_pm2p5_ambient_aerosol_in_air"
            raw[V].values[:]=(raw[V].values-281.)*.45+.40
            raw[V].values[-1,-1]=-.56
            raw[V].values[0,0]=-.39
            model=dict(unit=units,nonnegative=True)
            bounds=(0.,None)
        else:
            units,var="1","fractional_vegetation_cover"
            raw[V].values[:]=(raw[V].values-281.)*.026+.24
            raw[V].values[-1,-1]=1.24
            raw[V].values[0,0]=1.18
            options["target_valid_range"]=[0.,1.]
            model=dict(unit=units,nonnegative=True)
            bounds=(0.,1.)
        raw[V].attrs.update(units=units,physical_variable=var,physical_definition="native instantaneous modeled "+var+" at actual grid centres")
        obs=obs.copy(deep=True);obs["unit"]=units;obs["variable"]=var
        q=raw[V].clip(min=bounds[0],max=bounds[1]).interp(
          lat=xr.DataArray(obs.latitude.values,dims="station"),lon=xr.DataArray(obs.longitude.values,dims="station"))
        obs["value"]=.74*q.values+(.12 if i=="04-100" else .30)
        params["calibration_observations"]=obs
        c=replace(c,model_constraints=model)
        site=(0,0)
    step=("a",OPS[i],a,options);b=("b",AFFINE,["a"],{})
    return replace(c,sources=tuple(wrap(d) for d in [raw,*extra]),parameters=params),step,b,site

@pytest.mark.parametrize("i",tuple(OPS))
@pytest.mark.parametrize("alt",[False,True])
def test_affine_native_numeric_original_field_and_separate_actual_station(tmp_path,i,alt):
    c,a,b,site=setup(i,alt)
    raw=c.sources[0].dataset; obs=c.parameters["calibration_observations"]
    first=run(c,graph(a)).data.dataset
    assert first.time.ndim==0 and first.time.values==raw.time.values
    if i=="04-035": assert first[V].values[site]==0 and raw[V].values[site]<0
    if i=="04-100": assert first[V].values[site]==1 and raw[V].values[site]>1
    if i=="04-075":
        np.testing.assert_allclose(first[V],.68*raw[V]+.32*c.sources[1].dataset[V],atol=1e-10)
    result=run(c,graph(a,b));prod=result.data.dataset
    rep=result.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert rep.get("reference_used") is False and rep["training_count"]==len(obs)
    assert rep["verified_station_affine_utc"]==str(raw.time.values)
    np.testing.assert_allclose(prod[V],rep["slope"]*first[V]+rep["intercept"],atol=1e-10,rtol=0)
    moved=raw.copy(deep=True)
    if i=="04-100":moved[V].values[site]=.72
    else:moved[V].values[site]+=.82
    newer=run(replace(c,sources=(wrap(moved),*c.sources[1:])),graph(a,b)).data.dataset
    va=float(abs(newer[V]-prod[V]).max())
    assert va> .04
    other=obs.copy(deep=True)
    delta=.028 if i=="04-100" else .40
    other["value"]+=delta
    r=run(replace(c,parameters={**c.parameters,"calibration_observations":other}),graph(a,b)).data.dataset
    np.testing.assert_allclose(r[V]-prod[V],delta,atol=1e-9,rtol=0)
    wrong=obs.copy(deep=True);wrong["time"]=[(pd.Timestamp(x)+pd.Timedelta(minutes=17)).isoformat() for x in obs["time"]]
    with pytest.raises(ValueError,match="(?i)times differ|exact.*UTC|same.*UTC|has no usable"):
        run(replace(c,parameters={**c.parameters,"calibration_observations":wrong}),graph(a,b))
    tagged=obs.copy(deep=True)
    tagged.attrs["source_id"]=c.sources[-1].dataset.attrs["source_id"].upper()
    with pytest.raises(ValueError,match="(?i)distinct|independent"):
        run(replace(c,parameters={**c.parameters,"calibration_observations":tagged}),graph(a,b))
    tested=obs.copy(deep=True)
    held=tested.iloc[:1].assign(value=1.e6,station_id="never-fit-protected",split="holdout")
    tested=pd.concat([tested,held],ignore_index=True)
    tested.attrs.update(obs.attrs)
    held_product=run(replace(c,parameters={**c.parameters,"calibration_observations":tested}),graph(a,b)).data.dataset
    np.testing.assert_array_equal(held_product[V],prod[V])
    if i=="04-100":
        obs_phys=obs.copy(deep=True)
        obs_phys["value"]+=.24  # all stations still in [0,1], extrapolation on the clipped pane is not
        with pytest.raises(ValueError,match="fractional vegetation range"):
            run(replace(c,parameters={**c.parameters,"calibration_observations":obs_phys}),graph(a,b))
    persisted(prod)
    emit(i,alternate=alt,entry="registered",UTC=str(prod.time.values),only_A=va,only_B=delta,
         forged_calibration_alias_refused=True,held_values_inert=True,NetCDF=True)

def simple_raw_partner(template,vals=None):
    v=next(k for k in template.data_vars if "lat" in template[k].dims and "lon" in template[k].dims
           and template[k].attrs.get("physical_variable"))
    keep=[v]+[t for t in ("lat_bnds","lon_bnds","lat_bounds","lon_bounds","time_bounds") if t in template]
    # Fresh separate model archive with independently chosen values on identical authorized support.
    out=template[keep].copy(deep=True)
    out.attrs={k:template.attrs[k] for k in ("crs","time_basis") if k in template.attrs}
    out.attrs.update(source_id="independent native backup-model archive",source_role="model_estimate")
    if vals is not None:out[v].values[:]=vals
    return out,v

def helpers(i,alt):
    if i!="04-053":
        meth="spatial.xarray_max" if i=="04-038" else "spatial.xarray_min"
        c,raw,g,_,_=spatial_fixture("spatial.xarray_max",alt=alt)
        a=("a",meth,["source:0"],{})
        return replace(c,parameters={"target_grid":g}),a,V
    c,g,t=visible_fixture(False);raw,c2=(x.dataset for x in c.sources);v=next(k for k in raw.data_vars if raw[k].attrs.get("units")=="K")
    for d in (raw,c2):
        d[v].attrs.update(spatial_semantics="grid_estimate")
        d.attrs.update(time_basis="UTC")
    if alt:
        shift=np.timedelta64(37,"D")
        raw=raw.assign_coords(time=raw.time+shift);c2=c2.assign_coords(time=c2.time+shift)
        raw.time.attrs.update(timezone="UTC");c2.time.attrs.update(timezone="UTC")
        t=t+shift
    a=("a",MOD,["source:0","source:1"],dict(fine_index=0,residual_strength=.67 if alt else .73))
    return replace(c,sources=(wrap(raw),wrap(c2)),parameters={"raster_target_times":list(map(str,t[1:6]))}),a,v

@pytest.mark.parametrize("i",["04-038","04-053","04-068"])
@pytest.mark.parametrize("alt",[False,True])
def test_fallback_from_live_producer_fills_only_independent_primary_gaps(i,alt):
    c,a,V0=helpers(i,alt)
    A=run(c,graph(a));af=A.data.dataset
    arr=af[V0]
    # A is used only at the truly missing cells of an independent primary.
    # The primary is not a labelled copy of A's predictions.
    p,v=simple_raw_partner(af,293.+.052*np.arange(arr.size).reshape(arr.shape)+.28*np.cos(np.arange(arr.size).reshape(arr.shape)))
    assert v==V0
    holes=np.array([0,arr.size//2,arr.size-1])
    mask=np.isin(np.arange(arr.size),holes).reshape(arr.shape)
    p[v].values[mask]=np.nan
    b=("b",F,["a",f"source:{len(c.sources)}"],dict(primary_index=1))
    ctx=replace(c,sources=(*c.sources,wrap(p)))
    got=run(ctx,graph(a,b)).data.dataset
    np.testing.assert_allclose(got[v],np.where(mask,af[v],p[v]),atol=1e-10,rtol=0)
    assert got[v].attrs["spatial_semantics"]==af[v].attrs["spatial_semantics"]
    np.testing.assert_array_equal(got["modeled_spatial_fallback_mask"],mask)
    assert got[v].attrs["source_role"]=="model_estimate"
    app=c.sources[0].dataset.copy(deep=True)
    app[v].values[:]+=.43
    switched=run(replace(ctx,sources=(wrap(app),*ctx.sources[1:])),graph(a,b)).data.dataset
    effect=(switched[v]-got[v]).values
    assert float(abs(effect[mask]).min())>.1
    np.testing.assert_array_equal(effect[~mask],0.)
    other=p.copy(deep=True);other[v].values[~mask]+=.71
    moved_b=run(replace(ctx,sources=(*ctx.sources[:-1],wrap(other))),graph(a,b)).data.dataset
    np.testing.assert_allclose(moved_b[v]-got[v],np.where(mask,0,.71),rtol=0,atol=1e-10)
    wrong=p.assign_coords(time=p.time+np.timedelta64(16,"m"))
    wrong.time.attrs.update(p.time.attrs)
    with pytest.raises(ValueError,match="(?i)time|UTC|align|epoch|coordinates"):
        run(replace(ctx,sources=(*ctx.sources[:-1],wrap(wrong))),graph(a,b))
    wrong_support=p.copy(deep=True);wrong_support[v].attrs["spatial_semantics"]="point_estimate" if arr.attrs["spatial_semantics"]!="point_estimate" else "cell_mean"
    with pytest.raises(ValueError,match="(?i)spatial_semantics|support"):
        run(replace(ctx,sources=(*ctx.sources[:-1],wrap(wrong_support))),graph(a,b))
    net=read_artifact(got,v)
    np.testing.assert_array_equal(net[v],got[v])
    np.testing.assert_array_equal(net.time,af.time)
    emit(i,alternate=alt,entry="registered",A_native_support=arr.attrs["spatial_semantics"],only_A=float(abs(effect[mask]).min()),
         only_B=.71,real_gap_count=3,NetCDF=True)


@pytest.mark.parametrize("i",tuple(OPS))
@pytest.mark.parametrize("alt",[False,True])
def test_desktop_verified_affine_uses_full_original_support(tmp_path,i,alt):
    c,a,b,_=setup(i,alt)
    model=[(f"a{i}.nc",bundle.dataset,V) for i,bundle in enumerate(c.sources)]
    cal=c.parameters["calibration_observations"]
    obs=table_dataset(cal,crs="EPSG:4326").assign_attrs(cal.attrs)
    obs.attrs.update(ecodata_resource_role="calibration_observations",ecodata_resource_variable=V,
                     ecodata_resource_for=c.sources[0].dataset.attrs["source_id"],ecodata_resource_provenance="measured",split="train")
    geo=c.parameters["target_grid"].assign(geometry=(("lat","lon"),
        np.zeros((len(c.target_lat),len(c.target_lon))),dict(units="1")))
    names=[item[0] for item in model]
    selected=names+["g-target.nc"]
    files=model+[("m-original-stations.nc",obs,"value"),("g-target.nc",geo,"geometry")]
    x=(a[0],a[1],names,a[3])
    sc,row=station_desktop(tmp_path/"native",files,x,b,
                            explicit={"target_grid":"g-target.nc"},selected=selected)
    prod,receipt=reopen_desktop(sc,row)
    ref=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(prod[V],ref[V],atol=1e-9,rtol=0)
    assert receipt["output_read_back"] and prod.time.values==ref.time.values
    emit(i,alternate=alt,entry="ordinary_desktop_verify_select",UTC=str(prod.time.values),NetCDF=True)


@pytest.mark.parametrize("i",["04-038","04-053","04-068"])
def test_modeled_fill_rejects_alias_wrong_footprint_or_scoring_source(i):
    c,a,V0=helpers(i,False)
    af=run(c,graph(a)).data.dataset
    p,v=simple_raw_partner(af,292.+.017*np.arange(af[V0].size).reshape(af[V0].shape))
    p[v].values.flat[1]=np.nan
    b=("b",F,["a",f"source:{len(c.sources)}"],dict(primary_index=1))
    def execute(q):
        return run(replace(c,sources=(*c.sources,wrap(q))),graph(a,b)).data.dataset
    assert np.isfinite(execute(p)[v]).all()
    complete=p.copy(deep=True);complete[v].values.flat[1]=293.
    with pytest.raises(ValueError) as event:
        execute(complete)
    assert event.value.details["kind"]=="no_new_information",event.value
    with pytest.raises(ValueError,match="(?i)distinct|independent"):
        execute(p.assign_attrs(source_id=af.attrs["source_id"].upper()))
    with pytest.raises(ValueError,match="(?i)held|protected|scoring"):
        execute(p.assign_attrs(split="holdout"))
    bad=p.copy(deep=True);bad[v].attrs.update(physical_definition="different physical estimator at the same coordinate labels")
    with pytest.raises(ValueError,match="(?i)physical definition"):
        execute(bad)
    if i!="04-053":
        wrong=p.copy(deep=True);bound=wrong.lat.attrs.get("bounds") or wrong.lat.encoding.get("bounds")
        wrong[bound].values[:]+=.018
        with pytest.raises(ValueError,match="(?i)footprint|bounds"):
            execute(wrong)
    else:
        centres=[item.dataset.copy(deep=True) for item in c.sources]
        for d in centres:d[v].attrs["spatial_semantics"]="cell_mean"
        p[v].attrs["spatial_semantics"]="cell_mean"
        with pytest.raises(ValueError,match="(?i)visible centre estimates are not areal"):
            run(replace(c,sources=tuple(map(wrap,(*centres,p)))),graph(a,b))
