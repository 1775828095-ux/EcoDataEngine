"""C8 exact original pairs, measured anchors and true end-to-end contrasts."""
from dataclasses import replace
from io import BytesIO
import json
import os

import numpy as np
import pandas as pd
import xarray as xr
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import grid_edges
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle006_fusion_pairs import cells_with_edges
from test_fix50_cycle003_fusion_pairs import spatial_case,swap
from test_fix50_cycle005_fusion_pairs import checked_area
from test_remediation007_original_measured_areas import configure,move_only_a,operators,scene

SEALED=os.getenv("FUSION_C8_SEALED")=="1"
C="raster_task.coarse_consistency"
MASK="coarse_projection_used_as_numeric_prior"
AOPS={
    "08-081":"quality.robust_spike_mask","09-001":"spatial.regrid.nearest","09-009":"spatial.xarray_max",
    "09-023":"spatial.regrid.bilinear","09-024":"spatial.xarray_min","09-041":"raster_task.pchip",
}

def report(id,variant,**more):print(json.dumps(dict(original_id=id,variant=variant,**more)))


def persist(d,v):
    (_,payload),_=artifact(d,"actual-live-area.nc",v)
    with xr.open_dataset(BytesIO(payload)) as ds:return ds.load()


def setup_native(id,variant):
    c,src,a,fine=spatial_case("spatial.xarray_min");v=c.variable
    a=(a[0],AOPS[id],a[2],{})
    t=src.time+np.timedelta64(47*variant,"D")
    t.attrs=dict(time_basis="UTC")
    src=src.drop_vars("time_bounds").assign_coords(time=t).copy(deep=True)
    meta=dict(src[v].attrs,temporal_semantics="instantaneous",physical_definition="instantaneous screen-height dry-bulb air temperature",spatial_semantics="cell_mean",cell_methods="area: mean")
    src[v].attrs=meta
    if variant:
        src[v].values+=.31*np.sin(np.indices(src[v].shape).sum(0)*.79)
    coarse=cells_with_edges(grid_edges(fine,"lat")[::2],grid_edges(fine,"lon")[::2],v,
                np.array([[279.21,279.96],[280.87,281.16]])+.244*variant,meta,
                identity=f"original independent coarse area sensor {variant}",role="measured",clock=t)
    if id=="08-081":
        s=fine.copy(deep=True).assign_coords(time=t).assign_attrs(
            source_id=f"independent original fine model with controlled telemetry spike {variant}",source_role="simulation",time_basis="UTC")
        s[v]=(("lat","lon"),np.array([[278.8,279.25,279.42,279.73],[279.14,279.41,279.68,279.81],
            [280.32,280.5,281.0,281.2],[280.6,280.65,281.12,281.39]])+.145*variant,
            dict(meta,source_role="simulation"))
        s[v].values[0,0]=376.5+15*variant
        s[v].values[3,3]=np.nan
        src=s
        a=(a[0],a[1],a[2],{"clip_mode":"nan","k_sigma":8.5})
    elif id=="09-041":
        a=(a[0],a[1],a[2],{})
    c=replace(swap(c,src),model_constraints={"unit":meta["units"],"nonnegative":True},
        parameters={**c.parameters,"coarse_reference":coarse})
    return c,src,a,fine,coarse


@pytest.mark.parametrize("id",AOPS)
@pytest.mark.parametrize("variant",[0,1])
def test_actual_raster_values_are_soft_only_and_measured_B_anchors_area(id,variant):
    c,src,a,fine,coarse=setup_native(id,variant);v=c.variable
    b=("B_actual_measured_coarse_areas",C,[a[0]],{})
    flow=graph(a,b)
    pre=run(c,graph(a)).data.dataset
    if id=="08-081":
        assert int(np.isfinite(pre[v]).sum())==14 and np.isnan(pre[v].values[0,0])
    elif id in {"09-009","09-024"}:
        stat="max" if id=="09-009" else "min"
        assert pre[v].attrs["spatial_semantics"]==f"cell_{stat}"
        assert backend_report(run(c,graph(a)),a[1])[f"actual_destination_{stat}imum_bounds_preserved"]
    else:
        assert pre[v].attrs["spatial_semantics"]=="grid_estimate"
    if SEALED:
        with pytest.raises(DAGError) as refused:
            run(c,flow)
        report(id,variant,baseline_refusal=str(refused.value),A_executed=True)
        return
    result=run(c,flow);out=result.data.dataset
    witness=backend_report(result,C)
    assert witness["actual_raster_used_only_as_soft_area_prior"]==a[1]
    assert witness["original_coarse_measured_area_used"] and witness["coarse_constraint_spherical_area"]
    assert out[v].attrs["source_role"]=="model_estimate" and out[v].attrs["spatial_semantics"]=="cell_mean"
    mat=operators(fine,coarse);prior=pre[v].values.ravel();truth=coarse[v].values.ravel()
    usable=np.isfinite(prior)
    if usable.all():
        want=prior+mat.T@np.linalg.solve(mat@mat.T,truth-mat@prior)
        np.testing.assert_allclose(out[v].values.ravel(),want,rtol=0,atol=1e-8)
    else:
        assert witness["coarse_quarantined_not_used"]==witness["coarse_originally_missing_not_used"]==1
        np.testing.assert_array_equal(out[MASK].values.ravel(),usable)
        want=prior.copy()
        for i in range(len(truth)):
            support=mat[i]!=0
            missing=support&~usable
            if missing.any():
                want[missing]=(truth[i]-mat[i,usable]@prior[usable])/mat[i,missing]
            else:
                weights=mat[i,support]
                want[support]+=weights*(truth[i]-weights@prior[support])/(weights@weights)
        np.testing.assert_allclose(out[v].values.ravel(),want,rtol=0,atol=1e-8)
    a1=src.copy(deep=True)
    if id=="08-081":
        a1[v].values[0,1]+=.47
        spike=src.copy(deep=True);spike[v].values[0,0]+=207.
        invalid=src.copy(deep=True);invalid[v].values[0,1]=np.nan
        np.testing.assert_array_equal(run(swap(c,spike),flow).data.dataset[v],out[v])
        with pytest.raises(DAGError,match="at most one unobserved"):
            run(swap(c,invalid),flow)
    else:
        a1[v].values[2:4,2:4]+=1.21
    b1=coarse.copy(deep=True);b1[v].values[1,0]+=.39
    da=float(abs(run(swap(c,a1),flow).data.dataset[v]-out[v]).max())
    db=float(abs(run(replace(c,parameters={**c.parameters,"coarse_reference":b1}),flow).data.dataset[v]-out[v]).max())
    assert min(da,db)>.09
    bad_b=(coarse.assign_attrs(source_role="model_estimate"),coarse.assign_attrs(partition="holdout"),
           coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m")),
           coarse.assign_attrs(source_id=src.attrs["source_id"].upper()))
    for resource in bad_b:
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"coarse_reference":resource}),flow)
    with pytest.raises(DAGError):
        run(swap(c,persist(pre,v)),graph(("B_detached",C,["source:0"],{})))
    saved=persist(out,v)
    error=checked_area(saved,coarse,v);assert error<1e-7
    if id=="08-081":np.testing.assert_array_equal(saved[MASK],out[MASK])
    netcdf(out,v)
    report(id,variant,A_only_K=da,B_measured_only_K=db,spherical_area_error_K=error,
           excludes_actual_QC_and_already_missing=(id=="08-081"),netcdf=True)


@pytest.mark.parametrize(("id","template"),[("08-088","07-047"),("09-030","08-022")])
@pytest.mark.parametrize("variant",[0,1])
def test_existing_true_area_path_uses_actual_original_points_or_EDK(id,template,variant):
    c,a,b,_,raw,fine,coarse,_=scene(template,variant);v=c.variable
    c=replace(c,target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values),
              parameters={**c.parameters,"target_grid":fine})
    flow=graph(a,b)
    local=configure(c,fine,scoped=False,a=a[1])
    pre=run(local,graph(a)).data.dataset
    assert pre[v].attrs["spatial_semantics"] in {"grid_estimate","point_estimate"}
    with pytest.raises(DAGError):
        run(local,flow)
    result=run(c,flow)
    assert backend_report(result,C)["actual_estimated_areas_from_independent_measured_anchors"]
    out=result.data.dataset
    after_a=run(move_only_a(c,a),flow).data.dataset
    newb=coarse.copy(deep=True); newb[v].values[1,0]+=1.34
    after_b=run(replace(c,parameters={**c.parameters,"coarse_reference":newb}),flow).data.dataset
    da=float(abs(after_a[v]-out[v]).max());db=float(abs(after_b[v]-out[v]).max());assert min(da,db)>.07
    if id=="09-030":
        d=c.sources[0].dataset.copy(deep=True);d[v].values[2:5,1:4]+=.78
        dd=float(abs(run(swap(c,d),flow).data.dataset[v]-out[v]).max());assert dd>.03
    else:dd=None
    for bad in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_role="simulation"),
                coarse.assign_coords(time=coarse.time+np.timedelta64(29,"m"))):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"coarse_reference":bad}),flow)
    assert out[v].attrs["source_role"]=="model_estimate"
    error=checked_area(persist(out,v),coarse,v);assert error<1e-7
    netcdf(out,v)
    report(id,variant,A_only=da,A_external_drift_only=dd,B_independent_measurement_only=db,area_error=error,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_native_hourly_nearest_numeric_recovery_as_soft_qp_prior(variant):
    c,_,_,fine,anchor=setup_native("09-023",variant);v=c.variable
    t=anchor.time.values-np.timedelta64(2,"h")
    hour=t+np.arange(5)*np.timedelta64(1,"h")
    raw=fine.copy(deep=True).assign_coords(time=("time",hour,{"time_basis":"UTC"})).assign_attrs(
        source_id=f"independent original native hourly model {variant}",source_role="simulation",time_basis="UTC")
    j,k=np.indices((fine.lat.size,fine.lon.size))
    values=np.stack([279.51+.24*j+.085*k+.093*j*k+.13*np.cos(j*.9-k*.31)+.115*i+.14*variant for i in range(len(hour))])
    coord=(1,2) if variant==0 else (2,1)
    values[(2,*coord)]=np.nan
    raw[v]=(("time","lat","lon"),values,dict(anchor[v].attrs,source_role="simulation"))
    points_y,points_x=np.meshgrid(np.linspace(fine.lat.values[0]+.015,fine.lat.values[-1]-.017,4),
                                  np.linspace(fine.lon.values[0]+.010,fine.lon.values[-1]-.019,4),indexing="ij")
    stations=pd.DataFrame(dict(time=pd.Timestamp(hour[2]).isoformat()+"Z",latitude=points_y.ravel(),
                  longitude=points_x.ravel(), value=(279.37+.21*j+.17*k+.09*j*k).ravel(),
                  station_id=[f"independent actual measured site {variant} {n}" for n in range(j.size)],
                  variable=anchor[v].attrs["physical_variable"],unit=anchor[v].attrs["units"],source_role="measured",
                  split="train",qc_flag="VALID"))
    stations.attrs.update(source_id=f"separate original hourly development thermometers {variant}",source_role="measured",
                          time_basis="UTC",temporal_semantics="instantaneous",crs="EPSG:4326")
    c=replace(swap(c,raw),observations=stations,parameters={**c.parameters,"observation_crs":"EPSG:4326",
                                     "alpha":1.,"beta":3.,"gamma":.04,"adaptive":False,"eps_abs":1e-9,"eps_rel":1e-9})
    a=("actual_hourly_nearest","baseline.temporal_nearest",["source:0"],{})
    b=("physical_QP","downscale.qp",[a[0]],{})
    flow=graph(a,b)
    pre=run(c,graph(a)).data.dataset
    assert int(pre[pre[v].attrs["recovery_mask"]].sum())==1 and np.isfinite(pre[v]).all()
    if SEALED:
        with pytest.raises(DAGError) as exc:
            run(c,flow)
        report("09-052",variant,baseline_refusal=str(exc.value),A_executed=True)
        return
    result=run(c,flow)
    hook=backend_report(result,b[1])
    assert hook["actual_hourly_nearest_used_only_as_soft_QP_prior"] and hook["actual_recovered_cells_in_measured_hour"]==1
    out=result.data.dataset
    assert out.time.values[0]==anchor.time.values and out.time.size==1
    a1=raw.copy(deep=True);a1[v].values[(1,*coord)]+=.89;a1[v].values[(3,*coord)]+=.89
    rip=run(swap(c,a1),graph(a)).data.dataset[v].isel(time=2)-pre[v].isel(time=2)
    assert np.count_nonzero(rip)==1 and float(rip.values[coord])==pytest.approx(.89)
    outa=run(swap(c,a1),flow).data.dataset
    b1=anchor.copy(deep=True);b1[v].values[1,0]+=.43
    outb=run(replace(c,parameters={**c.parameters,"coarse_reference":b1}),flow).data.dataset
    s1=stations.copy(deep=True);s1.loc[6,"value"]+=.84
    outs=run(replace(c,observations=s1),flow).data.dataset
    da=float(abs(outa[v]-out[v]).max());db=float(abs(outb[v]-out[v]).max());dst=float(abs(outs[v]-out[v]).max())
    assert min(da,db,dst)>.045
    for q in (anchor.assign_attrs(source_role="simulation"),anchor.assign_coords(time=anchor.time+np.timedelta64(1,"h")),
              anchor.assign_attrs(partition="holdout"),anchor.assign_attrs(source_id=raw.attrs["source_id"].upper())):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"coarse_reference":q}),flow)
    with pytest.raises(DAGError,match="must start with original unscored"):
        run(swap(c,raw.assign_attrs(partition="holdout")),flow)
    bad=stations.copy(deep=True);bad.attrs["partition"]="holdout"
    with pytest.raises(DAGError):
        run(replace(c,observations=bad),flow)
    with pytest.raises(DAGError):
        run(swap(c,persist(pre,v)),graph(("detached",b[1],["source:0"],b[3])))
    saved=persist(out,v)
    er=checked_area(saved.isel(time=0),anchor,v)
    assert er<1e-7
    assert out.attrs["source_role"]=="model_estimate"
    netcdf(out,v)
    report("09-052",variant,A_new_recovered_plane_only_K=da,B_measured_coarse_only_K=db,B_measured_stations_only_K=dst,
           measured_area_error_K=er,selected_actual_UTC=str(saved.time.values[0]),netcdf=True)


@pytest.mark.parametrize("id",AOPS)
def test_c8_ordinary_desktop_with_given_graph_discovers_independent_raw_resources(tmp_path,id):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    c,model,a,fine,coarse=setup_native(id,0);v=c.variable
    outputs=[]
    for variant in ("original","alter one A cell"):
        folder=tmp_path/variant;folder.mkdir()
        src=model.copy(deep=True).assign_attrs(split="development")
        if variant!="original":
            if id=="08-081":src[v].values[0,1]+=.47
            else:src[v].values[2:4,2:4]+=1.21
        src.to_netcdf(folder/"src.nc")
        for role,ds in (("target_grid",fine),("coarse_reference",coarse)):
            d=ds.assign_attrs(ecodata_resource_role=role,
                ecodata_resource_provenance="measured" if role=="coarse_reference" else "geometry",
                ecodata_resource_for=model.attrs["source_id"],ecodata_resource_variable=v,split="development")
            if role=="target_grid":
                d["geometry_carrier"]=(("lat","lon"),np.ones((d.lat.size,d.lon.size)),{"units":"1"})
            d.to_netcdf(folder/(role+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};approved={}
        for i,row in enumerate(scan["rows"],1):
            name="geometry_carrier" if row["name"]=="target_grid.nc" else v
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]={"variable_name":name}
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["src.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,protocol,approved)
        G=graph((a[0],a[1],[ids["src.nc"]],a[3]),("B",C,[a[0]],{}))
        row=field_workflow_option({"graph":G},{"id":"c8_auto_original_measured_coarse","field_workflow_protocol":protocol})
        assert row["resource_bindings"]=={k:ids[k+".nc"] for k in ("target_grid","coarse_reference")}
        assert {x["role"] for x in row["automatic_connections"]}=={"target_grid","coarse_reference"}
        verify(scan,[row])
        assert row["field_trial_passed"],[t.get("failure") for t in row["field_trials"]]
        result=selected_result(scan,row)
        receipt,=result["original_report"]
        assert receipt["output_read_back"] and [n["algorithm"] for n in receipt["executed_graph"]["nodes"]]==[a[1],C]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as saved:
            assert checked_area(saved,coarse,v)<1e-7
            if id=="08-081":assert int(saved[MASK].sum())==14
            outputs.append(saved[v].values.copy())
    da=float(abs(outputs[1]-outputs[0]).max());assert da>.1
    print(f"C8_DESKTOP_GIVEN_GRAPH {id} A_only_K={da:.12f}, two auto original resources, persisted")
