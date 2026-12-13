"""Five exact identities, not equivalent modern aliases; two complete cases."""
from dataclasses import replace
import json
import os

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from ecodata.algorithms.raster_reconstruction_task import grid_edges, overlap_weights
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,shape,geometry,ref_linear
from test_remediation002_ordinary_centre_routes import kriging
from test_remediation003_physical_centre_routes import bins

ROLE="centre_intermediate_target_grid"
L="raster_task.station.metpy_linear"
O="raster_task.station.pykrige_ordinary"
CENTRES={"05-020":("spatial.conservative",O),"05-055":("spatial.xarray_cubic",L),
         "05-060":("spatial.nearest",L),"05-065":("raster_task.spatial.nearest",O),
         "05-080":("spatial.nearest",O)}


def fixture(rid,variant=0):
    from ecodata.algorithms.contracts import AlgorithmContext

    a,b=CENTRES[rid]
    raw,mid,g=shape("spatial.xarray_mean" if rid=="05-020" else "spatial.regrid.nearest",variant)
    iy,ix=np.indices(raw[VAR].shape)
    raw[VAR].values[:]+=.094*np.sin(.58*iy+.84*ix+.217*variant)
    if rid=="05-020":
        raw=bins(raw); mid=bins(mid)
        raw[VAR].attrs.update(spatial_semantics="cell_mean",cell_methods="area: mean")
    if variant:
        g=geometry(g.lat+.0031,g.lon-.0041,"separate alternate final centres",raw.time.values)
    c=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(g.lat.values),tuple(g.lon.values),
        model_constraints={"unit":"K"},parameters={ROLE:mid,"target_grid":g})
    return c,raw,mid,g,("A",a,["source:0"],{}),("B",b,["A"],{})


def pair(rid,variant,*,old_cubic=False):
    c,raw,mid,g,A,B=fixture(rid,variant)
    prior=run(replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                     parameters={"target_grid":mid}),graph(A)).data.dataset
    if old_cubic:
        c=replace(c,parameters={"cubic_target_grid":mid,"target_grid":g})
    f=run(c,graph(A,B));out=f.data.dataset
    if rid=="05-020":
        wy=overlap_weights(grid_edges(raw,"lat"),grid_edges(mid,"lat"),latitude=True)
        wx=overlap_weights(grid_edges(raw,"lon"),grid_edges(mid,"lon"))
        np.testing.assert_allclose(prior[VAR],wy@raw[VAR].values@wx.toarray().T,rtol=0,atol=1e-8)
        assert backend_report(f,A[1])["verified_true_area_intermediate"]
    if rid in {"05-060","05-065","05-080"}:
        oracle0=raw[VAR].sel(lat=mid.lat,lon=mid.lon,method="nearest")
        np.testing.assert_array_equal(prior[VAR],oracle0)
    oracle=kriging(prior,g) if B[1]==O else ref_linear(prior,g)
    np.testing.assert_allclose(out[VAR],oracle,atol=1e-9,rtol=0)
    for ax in ("lat","lon"):np.testing.assert_array_equal(out[ax],g[ax])
    assert out.time.values==g.time.values
    br=backend_report(f,B[1]);assert br["boundary_extended_pixels"]==0
    if not old_cubic:
        assert br["destination_area_statistic_verified"] is False and out[VAR].attrs["source_role"]=="model_estimate"
    flip=raw.copy(deep=True);flip[VAR].values[2:6,2:6]+=1.31
    changed=run(replace(c,sources=(EcoDataBundle(flip),)),graph(A,B)).data.dataset
    da=float(abs(out[VAR]-changed[VAR]).max());assert da>.50
    netcdf(out,VAR)
    print("STATION50V5 "+json.dumps(dict(rid=rid,case=variant,A_only=da,NC=True,
        oracle=float(abs(out[VAR].values-oracle).max()),verified_UTC=str(out.time.values),old_explicit_cubic=old_cubic)))


@pytest.mark.parametrize("rid",CENTRES)
@pytest.mark.parametrize("variant",[0,1])
def test_live_registered_numeric(rid,variant):
    pair(rid,variant)


@pytest.mark.parametrize("variant",[0,1])
def test_older_explicit_cubic_still_numerical(variant):
    pair("05-055",variant,old_cubic=True)


@pytest.mark.parametrize("rid",CENTRES)
def test_desktop_automatically_matches_checked_intermediate_and_final_geometry(rid,tmp_path):
    from contextlib import ExitStack
    from io import BytesIO
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs

    _,raw,mid,g,A,B=fixture(rid)
    raw=raw.drop_vars([n for n in raw.data_vars if n.endswith("_bounds")])
    for axis in ("lat","lon"):
        raw[axis].attrs.pop("bounds",None)
        old=raw[axis].values;dx=old[-1]-old[-2]
        raw=raw.reindex({axis:np.r_[old,old[-1]+dx,old[-1]+2*dx]},method="nearest")
    if rid=="05-020":raw=bins(raw)
    outs=[]
    for flavor in ("first","change A","change only geometry carrier"):
        folder=tmp_path/flavor;folder.mkdir()
        model=raw.copy(deep=True)
        if flavor=="change A":model[VAR].values[2:6,2:6]+=1.31
        model.to_netcdf(folder/"orig_model.nc")
        for role,src in ((ROLE,mid),("target_grid",g)):
            candidate=src.copy(deep=True).assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            candidate["geometry_carrier"]=(("lat","lon"),np.full((candidate.sizes["lat"],candidate.sizes["lon"]),
                              3.1 if flavor=="change only geometry carrier" else 1.),dict(units="1"))
            candidate.to_netcdf(folder/(role+".nc"))
        scan,_=Scanner().scan(folder)
        ids={}; fields={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="orig_model.nc" else "geometry_carrier"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;fields[fid]={"variable_name":name}
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["orig_model.nc"]]},{"target_unit":"K"},fields)
        include_training_resources(scan,protocol,fields)
        dag=graph(("A",A[1],[ids["orig_model.nc"]],{}),B)
        proposal=field_workflow_option({"graph":dag},{"id":"exact-c005-station-two-targets","field_workflow_protocol":protocol})
        assert proposal["resource_bindings"]=={role:ids[role+".nc"] for role in (ROLE,"target_grid")}
        assert {p["role"] for p in proposal["automatic_connections"]}=={ROLE,"target_grid"}
        if flavor=="first":
            with ExitStack() as stack,pytest.raises(ValueError,match="protected evaluation"):
                bind_workflow_inputs(scan,proposal["field_bindings"],proposal["graph"],stack,resources=proposal["resource_bindings"],
                    registry=platform_registry(),sample_phase="acceptance",variable=VAR)
        verify(scan,[proposal]);assert proposal["field_trial_passed"],proposal["field_trials"]
        picked=selected_result(scan,proposal); rep,=picked["original_report"]
        assert rep["output_read_back"] and [n["algorithm"] for n in rep["executed_graph"]["nodes"]]==[A[1],B[1]]
        with xr.open_dataset(BytesIO(picked["files"][0][1])) as disk:
            for ax in ("lat","lon","time"):np.testing.assert_array_equal(disk[ax],g[ax])
            assert disk[VAR].attrs["source_role"]=="model_estimate"
            outs.append(disk[VAR].values.copy())
    np.testing.assert_array_equal(outs[0],outs[2])
    shift=float(abs(outs[1]-outs[0]).max());assert shift>.50
    print("STATION50V5_DESKTOP "+json.dumps(dict(rid=rid,A_only=shift,NC=True,automatic_roles=2,
                     geometry_carrier_inert=True,formal_acceptance=False)))


@pytest.mark.parametrize("fault,match",[("holdout","protected model"),("wrong-time","different verified UTC"),
       ("false-area","true native cell means"),("outside","strictly inside"),
       ("same centre","strictly inside"),("bad boundary","fully supported nested footprints")])
def test_no_forged_or_unmatched_intermediate_centre_support(fault,match):
    c,raw,m,g,A,B=fixture("05-020" if fault in {"false-area","bad boundary"} else "05-080")
    if fault=="holdout":raw["partition"]=xr.DataArray("acceptance")
    if fault=="wrong-time":
        g=g.assign_coords(time=raw.time.values+np.timedelta64(40,"m"));g.time.attrs["time_basis"]="UTC"
    if fault=="false-area":raw[VAR].attrs["spatial_semantics"]="grid_estimate"
    if fault=="outside":g=geometry(g.lat-.12,g.lon,"outside upstream centres",raw.time.values)
    if fault=="same centre":g=geometry(m.lat,m.lon,"different file, same target",raw.time.values)
    if fault=="bad boundary":m.lat_bounds.values[:]+=.003
    c=replace(c,parameters={ROLE:m,"target_grid":g},target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    with pytest.raises(ValueError,match=match):run(c,graph(A,B))


@pytest.mark.parametrize("rid",[k for k in CENTRES if k!="05-055"])
@pytest.mark.parametrize("phase",[0,1])
def test_exact_old_shared_grid_or_current_no_false_distinct_target(rid,phase):
    c,raw,m,g,a,b=fixture(rid,phase)
    if os.getenv("BASELINE005")!="1":
        duplicate=geometry(m.lat,m.lon,"different resource but the same intermediate grid",raw.time.values)
        wrong=replace(c,target_lat=tuple(duplicate.lat.values),target_lon=tuple(duplicate.lon.values),
                      parameters={ROLE:m,"target_grid":duplicate})
        with pytest.raises(ValueError,match="strictly inside"):
            run(wrong,graph(a,b))
        return
    with pytest.raises(SchemaError,match="exact live spatial producer"):run(c,graph(a,b))
    fallback=replace(c,parameters={"target_grid":g})
    try:
        result=run(fallback,graph(a,b))
    except ValueError as exc:
        print("STATION50V5_BEFORE "+json.dumps(dict(rid=rid,case=phase,blocked=str(exc)[:1200])))
        return
    rec=backend_report(result,b[1])
    assert rec.get("no_operation") or "already on target grid" in str(rec) or not rec.get("upstream")
    print("STATION50V5_BEFORE "+json.dumps(dict(rid=rid,case=phase,no_additional_kernel=rec)))
