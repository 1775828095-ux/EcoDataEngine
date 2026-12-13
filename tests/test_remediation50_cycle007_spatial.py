"""C7 exact spatial cases: selection, history custody, and actual two-grid numerics."""
from dataclasses import replace
from io import BytesIO
import re

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import ValidationError
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

from test_batch024_prior_exact_spatial import backend_report
from test_batch025_extreme_preserve_roles_and_real_fallback import (
    V as RAIN, data as rain_case, node as rain_node, execute as rainfall_graph,
    verify_seal, perturb as rain_perturb,
)
from test_remediation003_train_temporal import shift_time
from test_remediation50_cycle001_spatial import (
    VAR, STAMP, COARSE, MID, QUERY, SOURCE, actual, field, context, put, attrs,
    areal, witness, rewrite, op, netcdf,
)
from test_remediation50_cycle004_spatial import timed_particulate
from test_remediation50_cycle005_spatial import identity_target, ALT
from test_remediation50_cycle006_spatial import timed_point

EXTREME="bias.xsdba_extreme"
SELECT="bridge.select_time"
KNN="baseline.temporal_calendar_knn"
SEM="temporal.semantic"
RESAMPLE="temporal.semantic_resample"
CLIP="constraint.series_nonnegative"
MEAN="spatial.xarray_mean"
BILINEAR="spatial.bilinear"
NEAREST="spatial.nearest"
RASTER_BILINEAR="raster_task.spatial.bilinear"
BILINEAR_GEOM="raster_bilinear_target_grid"


def test_actual_earlier_extreme_adjustment_then_exact_real_day_selection_not_new_B_values():
    for i in (0,1):
        app,history,gauge,_=rain_case()
        if i:
            app=shift_time(app,np.timedelta64(20,"D"))
            history,gauge=(shift_time(d,np.timedelta64(-366,"D")) for d in (history,gauge))
            app=rain_perturb(app,25,.37)
        # Don't assume a synthetic record is complete just because its dates exist.
        assert np.array_equal(history.time_bounds,gauge.time_bounds)
        assert history.attrs["source_id"]!=gauge.attrs["source_id"]
        assert history.time_bounds.values[-1,1]<app.time.values[0]
        peak=int(np.argmax(app[RAIN].values))
        chosen=np.unique([25,peak,259])
        a=rain_node("A",EXTREME,["source:0"])
        b=rain_node("B",SELECT,["A"],timestamps=list(map(str,app.time.values[chosen])))
        p,_=rainfall_graph([a],(app,),history,gauge)
        full,r=rainfall_graph([a,b],(app,),history,gauge)
        true=p.isel(time=chosen)
        # xsdba records the wall clock of each separate execution. Compare
        # everything except that exact runtime timestamp, not the algorithm
        # provenance or numeric values, coordinates, bounds and other attrs.
        records=[]
        for ds in (full, true):
            stable=ds.copy(deep=True)
            execution_history=stable[RAIN].attrs["history"]
            pattern=r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\](?= : Bias-adjusted with ExtremeValues)"
            normalized,n=re.subn(pattern,"[execution time]",execution_history,count=1)
            assert n==1 and normalized[len("[execution time]"):].strip()
            stable[RAIN].attrs["history"]=normalized
            records.append(stable)
        xr.testing.assert_identical(*records)
        assert backend_report(r,SELECT)["interpolated"] is False
        assert float(abs(full[RAIN]-app[RAIN].isel(time=chosen)).max())>.15
        moved,_=rainfall_graph([a,b],(rain_perturb(app,peak,1.19),),history,gauge)
        delta=float(abs(moved[RAIN]-full[RAIN]).max());assert delta>.8
        verify_seal(full,app.isel(time=chosen))
        unsupported=rain_node("B",SELECT,["A"],timestamps=[str(app.time.values[peak]+np.timedelta64(22,"m"))])
        with pytest.raises(ValueError,match="cannot fill missing"):
            rainfall_graph([a,unsupported],(app,),history,gauge)
        witness("07-032",variant=i+1,A_own_adjusted_value_carries=delta,NETCDF=True,
                prior_aligned_independent_measurement_days=len(history.time),B_exact_time_only=True)


@pytest.mark.parametrize("rid,method",[("07-077",BILINEAR),("07-080",NEAREST)])
def test_actual_timed_pollutant_grids_project_then_use_legacy_spatial_kernel(rid,method):
    for i,q in enumerate((MID,QUERY)):
        d=timed_particulate("cell_mean")
        d=d.assign(lat_bounds=d.lat_bounds.isel(time=0),lon_bounds=d.lon_bounds.isel(time=0))
        d.attrs.update(source_id="identified original native PM2.5 regional model",time_basis="UTC")
        c=context(d,q,var="pm25",unit="ug/m3",more={"nonnegative":True},
                  parameters={"target_grid":identity_target(q,"new independent station-domain reporting grid")})
        a,b=op("A",CLIP),op("B",method,"A")
        p=field(c,a);m=field(c,a,b)
        truth=p.pm25.interp(lat=list(q[0]),lon=list(q[1]),method="linear" if method==BILINEAR else "nearest")
        np.testing.assert_allclose(m.pm25,truth,rtol=0,atol=1e-10)
        without=d.pm25.interp(lat=list(q[0]),lon=list(q[1]),method="linear" if method==BILINEAR else "nearest")
        effect=float(abs(m.pm25-without).max());assert effect>.15
        np.testing.assert_array_equal(m.time_bounds,d.time_bounds)
        assert m.pm25.attrs["spatial_semantics"]=="grid_estimate"
        delta=float(abs(field(put(c,rewrite(d,var="pm25",jump=1.68+i*.64,
                    block=(slice(None),slice(4,7),slice(2,5)))),a,b).pm25-m.pm25).max());assert delta>.4
        with pytest.raises(ValueError,match="grid|lat|坐标"):
            actual(put(c,d.isel(lat=0,lon=0)),a,b)
        with pytest.raises(ValueError,match="nonnegative"):
            actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
        netcdf(m,"pm25")
        witness(rid,variant=i+1,A_only=delta,real_clipping_effect_at_B=effect,NETCDF=True,
                native_spatial_planes=3,station_not_broadcast=True)


def station_temperature(start,count,minutes,identity,*,historical=False):
    # Mean of the same physical quantity independent of native sampling frequency.
    base=timed_point(start,count,identity,mean=False)
    steps=np.timedelta64(minutes,"m")
    requested=np.datetime64(start,"ns")+np.arange(count)*steps
    bounds=np.column_stack((requested,requested+steps))
    d=base.assign_coords(time=xr.DataArray(bounds[:,1],dims="time",
                attrs=dict(time_basis="UTC",timezone="UTC",bounds="time_bounds")))
    d["time_bounds"]=(("time","bounds"),bounds)
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    n=np.arange(count)
    data=279.+.004*n+.75*np.sin(n/11.)+.9*np.cos(n/31.) if historical else 287.+.002*n+.7*np.sin(n/9.)
    d[VAR].data=data
    d[VAR].attrs.update(physical_definition="at the fixed survey station: UTC interval mean of near-surface temperature",
                        time_basis="UTC",source_role="measured" if historical else "forecast")
    d.attrs.update(split="train" if historical else "application",source_role="measured" if historical else "forecast")
    return d


def local_history(app,prior):
    return context(app,(None,None),parameters={
       "allow_training":True,"verified_station_target":station_target_from_dataset(prior,VAR),
       "prior_resources":{"training_reference":prior},
    })


def station_case(i,fine=30):
    start="2025-07-08" if not i else "2026-02-19"
    earlier="2024-06-19" if not i else "2025-01-27"
    app=station_temperature(start,48*(60//fine),fine,"independent near-surface forecast resource")
    prior=station_temperature(earlier,720,60,"separate earlier survey sensor archive",historical=True)
    prior.attrs["ecodata_resource_for"]=app.attrs["source_id"]
    return app,prior


def independent_calendar_estimates(h,clocks):
    import pandas as pd

    def design(times):
        index=pd.DatetimeIndex(times)
        hour=np.asarray(index.hour)*2*np.pi/24
        year=np.asarray(index.day_of_year)*2*np.pi/366
        return np.column_stack((np.sin(hour),np.cos(hour),np.sin(year),np.cos(year)))
    ordinary=h[VAR].values
    out=[]
    for x in design(clocks):
        d=np.linalg.norm(design(h.time.values)-x,axis=1)
        best=np.argsort(d)[:24]; distance=d[best]
        if np.any(distance==0):
            out.append(float(ordinary[best[distance==0]].mean()))
        else:
            w=1./distance
            out.append(float(np.dot(w,ordinary[best])/w.sum()))
    return out


@pytest.mark.parametrize("rid,name",[("07-049",SEM),("08-044",RESAMPLE)])
def test_complete_subhour_means_attempt_actual_semantic_to_hourly_KNN(rid,name):
    for i,rate in enumerate((30,15)):
        d,h=station_case(i,rate)
        per_hour=60//rate
        desired_gaps=np.array([8,21,39])
        d[VAR].values[desired_gaps*per_hour]=np.nan
        c=local_history(d,h)
        a,b=op("A",name,target_time_frequency="1h"),op("B",KNN,"A")
        p=field(c,a)
        result=actual(c,a,b)
        z=result.data.dataset
        truth=d[VAR].values.reshape(-1,per_hour).mean(axis=1)
        np.testing.assert_allclose(p[VAR],truth,rtol=0,atol=1e-10,equal_nan=True)
        np.testing.assert_array_equal(p.time_bounds.values,d.time_bounds.values.reshape(-1,per_hour,2)[:,[0,-1],[0,1]])
        assert np.isfinite(z[VAR]).all()
        assert float(z.lat)==float(d.lat) and float(z.lon)==float(d.lon)
        np.testing.assert_array_equal(z.time,p.time)
        np.testing.assert_array_equal(z.time_bounds,p.time_bounds)
        mask=z[VAR].attrs["recovery_mask"]
        np.testing.assert_array_equal(np.flatnonzero(z[mask]),desired_gaps)
        np.testing.assert_allclose(z[VAR].values[desired_gaps],
                independent_calendar_estimates(h,z.time.values[desired_gaps]),rtol=0,atol=1.e-9)
        kept=np.flatnonzero(np.isfinite(truth))
        np.testing.assert_allclose(z[VAR].values[kept],truth[kept],rtol=0,atol=1.e-10)
        proof=backend_report(result,name)["verified_fixed_site_hourly_mean"]
        assert proof["physical_station_copied_not_invented"]
        history=result.report["resource_preparation"]["entity_history"]
        assert history["actual_parent_verified"] and history["source_id"]==h.attrs["source_id"]
        assert np.datetime64(history["training_end"])<d.time_bounds.values[0,0]
        newapp=d.copy(deep=True);newapp[VAR].values[13*per_hour]+=.91*per_hour
        updated=field(local_history(newapp,h),a,b)
        ds_delta=(updated[VAR]-z[VAR]).values
        assert np.flatnonzero(abs(ds_delta)>1e-10).tolist()==[13] and ds_delta[13]==pytest.approx(.91)
        np.testing.assert_array_equal(ds_delta[desired_gaps],0)
        earlier=h.copy(deep=True);earlier[VAR].values+=.73
        rebuilt=field(local_history(d,earlier),a,b)
        ds_early=(rebuilt[VAR]-z[VAR]).values
        assert np.flatnonzero(abs(ds_early)>1e-10).tolist()==desired_gaps.tolist()
        np.testing.assert_allclose(ds_early[desired_gaps],.73,rtol=0,atol=1.e-10)
        future=shift_time(h,np.timedelta64(690,"D"))
        wrong_site=h.assign_coords(lat=h.lat+.09)
        wrong_epoch=d.copy(deep=True);wrong_epoch.time.attrs["time_basis"]="MEAN LOCAL TIME"
        held=h.assign(split=("time",np.where(np.arange(len(h.time))==4,"holdout","train")))
        for ref,reason in [(future,"strictly earlier"),(wrong_site,"same station ID and physical location"),
                           (held,"outside the training split")]:
            with pytest.raises(ValueError,match=reason):
                actual(local_history(d,ref),a,b)
        with pytest.raises((ValidationError,ValueError),match="actual UTC application|time_basis"):
            actual(local_history(wrong_epoch,h),a,b)
        netcdf(z,VAR)
        witness(rid,variant=i+1,NETCDF=True,new_aggregation=True,A_only_at_retained=.91,
                A_only_at_B_recovery=0.,independent_earlier_only_change_at_B=.73,
                calibrated_application_for_fit=False,earlier_measured_hours=len(h.time),
                actual_gap_filled=len(desired_gaps),registered_only=True)


def test_exact_select_time_does_not_provide_prior_training_values_to_knn():
    for i in (0,1):
        d,h=station_case(i,60)
        # Complete labels and real boundaries; these are controlled missing values,
        # not missing/extrapolated timestamps.
        d[VAR].values[[25,36]]=np.nan
        chosen=np.arange(20,43)
        a,b=op("A",SELECT,timestamps=list(map(str,d.time.values[chosen]))),op("B",KNN,"A")
        c=local_history(d,h)
        r=actual(c,a,b); z=r.data.dataset
        np.testing.assert_array_equal(z.time,d.time.isel(time=chosen))
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds.isel(time=chosen))
        truth=d[VAR].values[chosen]
        gaps=np.flatnonzero(np.isnan(truth)); known=np.flatnonzero(np.isfinite(truth))
        np.testing.assert_array_equal(z[VAR].values[known],truth[known])
        np.testing.assert_array_equal(np.flatnonzero(z[z[VAR].attrs["recovery_mask"]]),gaps)
        np.testing.assert_allclose(z[VAR].values[gaps],independent_calendar_estimates(h,z.time.values[gaps]),rtol=0,atol=1.e-9)
        changed=d.copy(deep=True);changed[VAR].values[2]+=55
        np.testing.assert_array_equal(field(put(c,changed),a,b)[VAR],z[VAR])
        prior=h.copy(deep=True);prior[VAR].values+=.67
        upd=field(local_history(d,prior),a,b)
        delta=upd[VAR].values-z[VAR].values
        np.testing.assert_allclose(delta[gaps],.67,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(delta[known],0)
        netcdf(z,VAR)
        witness("08-009",variant=i+1,NETCDF=True,real_time_selection_only=True,
                independent_earlier_history_effect=.67,known_values_passthrough=True)


def test_existing_registered_mean_to_raster_bilinear_numerics_with_two_individual_axes():
    for i,q in enumerate((QUERY,ALT)):
        d=attrs(areal("grid_estimate"))
        d[VAR].attrs["areal_support_status"]=UNVERIFIED_CENTRE_SUPPORT
        stage=identity_target(COARSE,"approved actual mean aggregation geometry")
        a,b=op("A",MEAN),op("B",RASTER_BILINEAR,"A")
        c=context(d,q,parameters={"target_grid":stage})
        p=field(c,a)
        r=actual(c,a,b);z=r.data.dataset
        np.testing.assert_array_equal(p.lat,COARSE[0]); np.testing.assert_array_equal(p.lon,COARSE[1])
        np.testing.assert_allclose(p[VAR],d[VAR].values.reshape(4,2,4,2).mean((1,3)),rtol=0,atol=1e-10)
        expected=p[VAR].interp(lat=list(q[0]),lon=list(q[1]),method="linear")
        np.testing.assert_allclose(z[VAR],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        dst=identity_target(q,"independent retained bilinear model target",STAMP)
        scoped=replace(c,target_lat=COARSE[0],target_lon=COARSE[1],
                       parameters={"target_grid":stage,BILINEAR_GEOM:dst})
        final=actual(scoped,a,b)
        np.testing.assert_allclose(final.data.dataset[VAR],z[VAR],rtol=0,atol=1.e-10)
        assert backend_report(final,RASTER_BILINEAR)["used_actual_mean_centres"]
        assert final.data.dataset[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
        for g,why in [
           (dst.assign_attrs(source_id=stage.attrs["source_id"]),"different verified"),
           (dst.assign_attrs(split="holdout"),"geometry-only"),
           (identity_target(q,"claimed wrong UTC",STAMP+np.timedelta64(16,"m")),"different verified UTC"),
           (dst.assign_coords(lon=[*q[1][:-1],COARSE[1][-1]+.09]),"outside the actual"),
        ]:
            with pytest.raises(ValueError,match=why):
                actual(replace(scoped,parameters={"target_grid":stage,BILINEAR_GEOM:g}),a,b)
        exact=identity_target(COARSE,"separate descriptor for existing exact locations",STAMP)
        with pytest.raises(DAGError,match="no new information") as skip:
            actual(replace(scoped,parameters={"target_grid":stage,BILINEAR_GEOM:exact}),a,b)
        assert skip.value.details["kind"]=="no_new_information"
        with pytest.raises(ValueError,match="destination area support"):
            actual(replace(scoped,model_constraints={"unit":"K","target_spatial_semantics":"cell_mean"}),a,b)
        with pytest.raises(ValueError,match="actual live mean producer"):
            actual(put(scoped,p),op("B",RASTER_BILINEAR))
        assert backend_report(r,RASTER_BILINEAR)["boundary_extended_pixels"]==0
        difference=float(abs(z[VAR]-d[VAR].interp(lat=list(q[0]),lon=list(q[1]))).max())
        assert difference>.01
        delta=float(abs(field(put(c,rewrite(d,jump=3.27+i*.59)),a,b)[VAR]-z[VAR]).max());assert delta>.5
        netcdf(z,VAR)
        witness("08-047",variant=i+1,A_only=delta,NUMERIC_vs_raw_geometry_only=difference,NETCDF=True)


def cutoff_fixture():
    d,_=station_case(0,60)
    d[VAR].values[39]=np.nan
    chosen=list(map(str,d.time.values[36:]))
    disguised=d.isel(time=slice(0,30)).copy(deep=True)
    disguised.attrs.update(source_role="measured",source_id="copied earlier part of application as archive",split="train")
    disguised[VAR].attrs.update(source_role="measured")
    return d,disguised,op("A",SELECT,timestamps=chosen),op("B",KNN,"A")


def test_knn_cannot_relabel_earlier_original_application_as_training_after_time_selection():
    d,copied,a,b=cutoff_fixture()
    for params in [{},{"station_history_application_start":str(d.time.values[43])}]:
        c=local_history(d,copied)
        with pytest.raises(ValueError,match="strictly earlier than the original application"):
            actual(replace(c,parameters={**c.parameters,**params}),a,b)
    # A different ID alone is not sufficient; numerical chronology decides.
    d,h=station_case(1,60)
    h=h.assign_attrs(source_id=d.attrs["source_id"])
    a=op("A",SELECT,timestamps=list(map(str,d.time.values[20:42])))
    with pytest.raises(ValueError,match="independent earlier measured"):
        actual(local_history(d,h),a,b)
    print("ORIGINAL_APPLICATION_CUTOFF_ENFORCED_NOT_FIRST_SELECTED_HOUR; CALLER_OVERRIDE_REFUSED")


def test_ordinary_desktop_automatically_binds_mean_then_bilinear_on_both_real_geometries(tmp_path):
    from copy import deepcopy
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from test_batch021_history_output_directions import graph

    d=attrs(areal("grid_estimate"))
    d[VAR].attrs["areal_support_status"]=UNVERIFIED_CENTRE_SUPPORT
    stage=(COARSE[0][:3],COARSE[1][:3])
    query=((31.42,31.79,32.15),(-105.52,-105.25,-104.86))
    out=[]
    for label,raw in (("actual",d),("A-only",rewrite(d)),("geometry-only-payload",d),("wrong-UTC",d)):
        folder=tmp_path/label;folder.mkdir()
        raw.to_netcdf(folder/"weather.nc")
        for role,axes in (("target_grid",stage),(BILINEAR_GEOM,query)):
            t=STAMP+np.timedelta64(19,"m") if role==BILINEAR_GEOM and label=="wrong-UTC" else STAMP
            file=identity_target(axes,"read-only authentic geometry role "+role,t).assign_attrs(
                ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            file["geometry_description"]=xr.DataArray(np.full((len(axes[0]),len(axes[1])),
                71.3 if label=="geometry-only-payload" else 1.),dims=("lat","lon"),attrs=dict(units="1"))
            file.to_netcdf(folder/(role+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};checked={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="weather.nc" else "geometry_description"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fid=f"D{i}.F{j}"
                    ids[row["name"]]=fid
                    checked[fid]=dict(variable_name=name)
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["weather.nc"]]},dict(target_unit="K"),checked)
        include_training_resources(scan,protocol,checked)
        g=graph(op("A",MEAN,ids["weather.nc"]),op("B",RASTER_BILINEAR,"A"))
        request=dict(id="automatic-reviewed-mean-bilinear",field_workflow_protocol=protocol)
        option=field_workflow_option(dict(graph=g),request)
        assert option["resource_bindings"]=={"target_grid":ids["target_grid.nc"],BILINEAR_GEOM:ids[BILINEAR_GEOM+".nc"]}
        if label=="actual":
            duplicate=deepcopy(protocol)
            extra=deepcopy(next(item for item in duplicate["sources"] if item.get("resource_role")==BILINEAR_GEOM))
            extra.update(id=f"source:{len(duplicate['sources'])}",field_id="D99.F1")
            duplicate["sources"].append(extra);duplicate["source_count"]+=1
            with pytest.raises(ValueError,match="More than one"):
                field_workflow_option(dict(graph=g),dict(request,field_workflow_protocol=duplicate))
        verify(scan,[option])
        if label=="wrong-UTC":
            assert not option["field_trial_passed"] and "different verified UTC" in str(option["field_trials"])
            continue
        assert option["field_trial_passed"],option["field_trials"]
        selected=selected_result(scan,option)
        receipt,=selected["original_report"]
        assert receipt["output_read_back"]
        assert [step["algorithm"] for step in receipt["executed_graph"]["nodes"]]==[MEAN,RASTER_BILINEAR]
        with xr.open_dataset(BytesIO(selected["files"][0][1])) as got:
            np.testing.assert_array_equal(got.lat,query[0]);np.testing.assert_array_equal(got.lon,query[1])
            np.testing.assert_array_equal(got.time,STAMP)
            np.testing.assert_array_equal(got.time_bounds,d.time_bounds)
            assert got[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
            out.append(got[VAR].values.copy())
    np.testing.assert_array_equal(out[0],out[2])
    delta=float(abs(out[1]-out[0]).max())
    assert delta>.5
    witness("08-047",desktop_A_only=delta,GIVEN_REVIEWED_GRAPH=True,NETCDF=True,geometry_payload_inert=True)
