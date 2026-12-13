"""Explicit live centre → measured-area constrained model, optionally remapped."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from scipy.sparse import kron

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT, uses_unverified_centre_support
from .native_nearest_edk import _identity
from .raster_ordinary_total_error import protected, surface
from .raster_reconstruction_task import edges, grid_edges, overlap_weights
from .workflow_station_ports import MEASURED

FINE="measured_area_prior_fine_grid"
STAGE="_executor_live_centre_measured_area_stage"
BOUND="_verified_live_centre_measured_area_plan"
RECEIPT="live_centre_measured_area_input"
OUT="actual_estimated_areas_from_independent_measured_anchors"
ESTIMATED="estimated_cell_mean_constrained_to_verified_coarse_area"
POINTS="bridge.points_to_grid"
RESIDUAL="fusion.residual"
EDK="fusion.kriging_edk"
NATURAL="station.metpy_natural_neighbor"
ORDINARY="raster_task.station.pykrige_ordinary"
REGRESSION="station.pykrige_regression"
COARSE="raster_task.coarse_consistency"
CONSERVATIVE=frozenset({"spatial.conservative","spatial.regrid.conservative"})
PRODUCERS=frozenset({POINTS,RESIDUAL,EDK,NATURAL,ORDINARY,REGRESSION})
MODEL={"model","model_estimate","forecast","simulation"}


def compile_stages(records, context):
    if FINE not in context.parameters:
        return {}
    if any(context.parameters.get(k) is not None for k in ("centre_intermediate_target_grid",
            "cubic_target_grid","raster_cubic_target_grid","raster_idw_target_grid","conservative_area_target_grid")):
        raise SchemaError("Competing stage geometry is not admitted in the measured-area soft prior graph")
    if context.parameters.get("target_crs") not in (None,"EPSG:4326"):
        raise SchemaError("All approved centres and physical cell areas need the same WGS84 coordinate reference")
    ops={key:row["operation"] for key,row in records.items()}
    effective=[(k,r) for k,r in records.items() if ops[k]!="source"]
    if len(effective) not in {2,3}:
        raise SchemaError("Measured-area soft prior needs an exact live centre and coarse graph, never a reloaded or ambiguous raster")
    coarses=[(k,r) for k,r in effective if ops[k]==COARSE]
    if len(coarses)!=1:
        raise SchemaError("Separate area anchors require exactly one actual coarse solve")
    c,row=coarses[0]
    p=row["parents"]
    if len(p)!=1 or ops[p[0]] not in PRODUCERS:
        raise SchemaError("Measured-area soft prior requires the actual live point/centre producer")
    a,=p
    original=records[a]["parents"]
    if len(original)!=(2 if ops[a]==RESIDUAL else 1) or any(ops[o]!="source" for o in original):
        raise SchemaError("Measured-area soft prior needs only auditable original parents for its actual centre producer")
    stages={a:("centre",ops[a],len(effective)==3),c:("project",ops[a],len(effective)==3)}
    if len(effective)==3:
        terminal=[(k,r) for k,r in effective if k not in stages]
        b,r=terminal[0]
        if ops[b] not in CONSERVATIVE or r["parents"]!=[c]:
            raise SchemaError("The complete constrained area product must be the actual parent of the final conservative remap")
        stages[b]=("remap",ops[a],True)
    return stages


def _protected_geometry(ds):
    from .native_nearest_edk import _protected,_ROLE_LABELS

    return (not _identity(ds) or ds.attrs.get("crs")!="EPSG:4326" or
        _protected(ds.attrs,*(v.attrs for v in ds.variables.values())) or
        str(ds.attrs.get("dataset_split","")).strip().casefold() in
             {"acceptance","holdout","validation","scoring","test","evaluation"} or
        str(ds.attrs.get("protected","")).strip().casefold() in {"true","1","yes"} or
        any(k in ds.variables for k in (*_ROLE_LABELS,"dataset_split","protected")))


def _geometry(ds, label, limit):
    if (not isinstance(ds,xr.Dataset) or _protected_geometry(ds) or set(ds.coords)!={"lat","lon"}
            or any(ds[k].dims!=(k,) for k in ("lat","lon"))
            or min(ds.sizes[k] for k in ("lat","lon"))<2 or ds.lat.size*ds.lon.size>limit):
        raise SchemaError(f"{label} needs identified finite WGS84 geometry and original bounds, not scoring or numerical data")
    names={ds[k].attrs.get("bounds") or ds[k].encoding.get("bounds") for k in ("lat","lon")}
    if None in names or len(names)!=2 or set(ds.data_vars)!=names:
        raise SchemaError(f"{label} needs explicit original lat/lon cell edges and no second numerical field")
    for k,bound in (("lat",90),("lon",180)):
        q=grid_edges(ds,k)
        if np.max(abs(q))>bound or not np.allclose(q,edges(ds[k]),atol=1e-9,rtol=0):
            raise SchemaError(f"{label} explicit area bounds differ from the actual executable rectilinear footprint")
    return ds


def _area_op(source,target):
    return kron(overlap_weights(grid_edges(source,"lat"),grid_edges(target,"lat"),latitude=True),
                overlap_weights(grid_edges(source,"lon"),grid_edges(target,"lon")),format="csr")


def _scope_areas(context, remap):
    p=context.parameters
    fine=_geometry(p[FINE],"Approved fine",256)
    coarse=p.get("coarse_reference")
    q=coarse.get(context.variable) if isinstance(coarse,xr.Dataset) else None
    if context.model_constraints.get("nonnegative") is not True:
        raise SchemaError("Measured area soft prior requires an explicitly verified nonnegative physical quantity")
    if (q is None or q.size>=fine.lat.size*fine.lon.size or not surface(coarse,q) or not _identity(coarse) or
            coarse.attrs.get("source_role") not in MEASURED or
            q.attrs.get("source_role",coarse.attrs.get("source_role")) not in MEASURED or
            q.attrs.get("spatial_semantics")!="cell_mean" or q.attrs.get("cell_methods")!="area: mean" or
            uses_unverified_centre_support(coarse,context.variable) or bool((q<0).any()) or
            _identity(fine)==_identity(coarse)):
        raise SchemaError("Soft prior requires a separate original measured nonnegative coarse area-mean field, not a point or modeled substitute")
    for axis in ("lat","lon"):
        name=coarse[axis].attrs.get("bounds") or coarse[axis].encoding.get("bounds")
        if not name or name not in coarse:
            raise SchemaError("Independent measured areas must record original coarse cell edges")
        u,v=grid_edges(fine,axis),grid_edges(coarse,axis)
        if (v.size<3 or not np.allclose(u[[0,-1]],v[[0,-1]],rtol=0,atol=1e-9)
                or not np.isclose(v[:,None],u[None,:],rtol=0,atol=1e-9).any(1).all()):
            raise SchemaError("Approved fine cells must exactly partition original measured coarse footprints")
    goal=None
    if remap:
        goal=_geometry(p.get("target_grid"),"Independent final conservative target",128)
        if (_identity(goal) in {_identity(fine),_identity(coarse)} or
                any(not np.array_equal(goal[k],w) for k,w in (("lat",context.target_lat),("lon",context.target_lon))) or
                all(np.array_equal(goal[k],fine[k]) for k in ("lat","lon")) or
                goal.lat.size*goal.lon.size>=fine.lat.size*fine.lon.size):
            raise SchemaError("Final conservative remap needs distinct independently approved genuinely coarser cells")
        constraints,transfer=_area_op(fine,coarse).toarray(),_area_op(fine,goal).toarray()
        if np.linalg.matrix_rank(np.vstack((constraints,transfer)),tol=1e-10)==np.linalg.matrix_rank(constraints,tol=1e-10):
            raise SchemaError("Final coarse footprint is fully determined by the known anchors; no A centre variation can remain")
    elif (p.get("target_grid") is not None and not p["target_grid"].identical(fine)
          or any(w is None or not np.array_equal(fine[k],w) for k,w in (
                ("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("Direct coarse solve must use the exact declared approved fine cells")
    return fine,coarse,goal


def _validate_measured_sites(context, ds, f, method):
    from .station_rf_model_feature import _checked_raw_station
    from .open_source_stations import verified_station_epoch

    raw=context.observations
    if (not isinstance(raw,pd.DataFrame) or not len(raw)<=250 or
            len(raw)<(8 if method==EDK else 4) or not _checked_raw_station(raw,f)
            or raw.duplicated(["latitude","longitude"]).any() or
            not np.isfinite(raw[["latitude","longitude","value"]].to_numpy(float)).all() or
            any(str(raw.attrs.get(key,"")).strip().casefold() in {"holdout","acceptance","true","1"} or
                key in raw and raw[key].astype(str).str.strip().str.casefold().isin({"holdout","acceptance","true","1"}).any()
                for key in ("dataset_split","protected"))
            or _identity(raw)==_identity(ds) or not _identity(raw) or
            context.parameters.get("observation_crs")!="EPSG:4326" or
            verified_station_epoch(raw,context)!=f.time.values):
        raise SchemaError("Soft prior needs a distinct original measured station cohort at the actual model UTC")
    return raw


def prepare(context, stage, parent):
    phase, method, remap=stage
    fine,coarse,goal=_scope_areas(context,remap)
    p=dict(context.parameters); p.pop(BOUND,None)
    if phase=="remap":
        ds=context.sources[0].dataset
        f=ds.get(context.variable)
        if (parent.get("algorithm")!=COARSE or not (parent.get("report") or {}).get(OUT)
                or not context.sources[0].history or context.sources[0].history[-1].method!=COARSE
                or not surface(ds,f) or f.attrs.get("areal_support_status")!=ESTIMATED
                or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="cell_mean" or
                any(not np.array_equal(grid_edges(ds,k),grid_edges(fine,k)) for k in ("lat","lon"))):
            raise SchemaError("Conservative B needs the actual new estimated cell means anchored by original measured coarse areas")
        return context
    ds=context.sources[0].dataset
    field=ds.get(context.variable)
    if phase=="project":
        report=parent.get("report") or {}
        prior=report.get(RECEIPT)
        if (parent.get("algorithm")!=method or not isinstance(prior,dict) or prior.get("method")!=method
                or not surface(ds,field) or str(field.time.values.astype("datetime64[ns]"))!=prior.get("epoch")
                or field.attrs.get("areal_support_status")!=UNVERIFIED_CENTRE_SUPPORT
                or field.attrs.get("source_role")!="model_estimate" or
                _identity(coarse)!=prior.get("coarse") or _identity(ds) not in prior.get("origins",())
                or any(not np.array_equal(ds[k],fine[k]) for k in ("lat","lon"))):
            raise SchemaError("Coarse solve needs actual same-UTC in-domain live centre values, not a detached or relabelled artifact")
        p[BOUND]=prior
        p["target_grid"]=fine
        return replace(context,observations=None,auxiliaries=() if method==REGRESSION else context.auxiliaries,
                       target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values),parameters=p)
    if (any(s.history for s in context.sources) or field is None or field.size>4096 or not _identity(ds)
            or (context.auxiliaries and method!=REGRESSION) or context.validation_reference is not None):
        raise SchemaError("Centre soft prior needs audited original data, not a detached or preprocessed source")
    # Bounds belong to the independent fine-area stage, not A's centre calculation.
    bare=xr.Dataset(coords={k:(k,fine[k].values.copy(),{a:v for a,v in fine[k].attrs.items() if a!="bounds"})
                            for k in ("lat","lon")},attrs=dict(fine.attrs))
    p["target_grid"]=bare
    if method==NATURAL:
        from .open_source_stations import METPY_TARGET_ROLE
        if (separate:=p.get(METPY_TARGET_ROLE)) is not None and (
                not isinstance(separate,xr.Dataset) or not separate.identical(bare)):
            raise SchemaError("An explicit Natural Neighbor geometry cannot conflict with the approved fine midpoint layout")
        p[METPY_TARGET_ROLE]=bare
    ready=replace(context,target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values),parameters=p)
    if method==POINTS:
        from .station_rf_points_lineage import original_point_fit

        if protected(ds,field):
            raise SchemaError("Original measured points may not come from protected partitions")
        original_point_fit(ready,ds,field,p.get("method","idw"))
        identities=(_identity(ds),)
    else:
        if (not surface(ds,field) or ds.attrs.get("source_role") not in MODEL
                or any(fine[k].values[0]<ds[k].values[0] or fine[k].values[-1]>ds[k].values[-1] for k in ("lat","lon"))):
            raise SchemaError("Centre soft prior needs a physical original finite model surface and in-domain target")
        if method==NATURAL:
            from .metpy_original_cohort import validate
            validate(ready)
            identities=(_identity(ds),_identity(context.observations))
        elif method==REGRESSION:
            from .gp_observation_interpolation_parent import _collateral

            elevation=_collateral(ready)
            stations=_validate_measured_sites(context,ds,field,method)
            if not elevation:
                raise SchemaError("Regression Kriging soft prior needs independently identified original elevation geometry")
            identities=(_identity(ds),_identity(stations),elevation)
        elif method==EDK:
            stations=_validate_measured_sites(context,ds,field,method)
            if any(not stations[c].between(ds[k].values[0],ds[k].values[-1]).all()
                   for k,c in (("lat","latitude"),("lon","longitude"))):
                raise SchemaError("EDK measured stations must remain inside actual original drift")
            identities=(_identity(ds),_identity(stations))
        elif method==RESIDUAL:
            raw=context.sources[1].dataset
            if (context.observations is not None or field.attrs.get("spatial_semantics")!="cell_mean"
                    or uses_unverified_centre_support(ds,context.variable)
                    or any(not np.array_equal(ds[k],fine[k]) or not np.array_equal(grid_edges(ds,k),grid_edges(fine,k))
                           for k in ("lat","lon")) or p.get("interpolation","linear")!="linear"
                    or p.get("outside_hull","nan")!="nan"
                    or not _identity(raw) or "value" not in raw or protected(raw,raw.value)):
                raise SchemaError("Residual centre prior needs its actual independently measured in-hull station correction and original fine background")
            p["outside_hull"]="nan"
            identities=(_identity(ds),_identity(raw))
        else:
            if (context.observations is not None or field.attrs.get("spatial_semantics")!="grid_estimate"
                    or min(field.shape)<3 or field.size>128 or
                    any(fine[k].values[0]<=ds[k].values[0] or fine[k].values[-1]>=ds[k].values[-1] for k in ("lat","lon"))):
                raise SchemaError("Raster Ordinary soft prior requires a bounded actual original model and strictly interior unmeasured centre estimates")
            identities=(_identity(ds),)
    distinct=(*identities,_identity(fine),_identity(coarse),*((_identity(goal),) if goal is not None else ()))
    if len(set(distinct))!=len(distinct) or "" in distinct:
        raise SchemaError("Measured area anchors, each fit input and every geometry must be distinct original resources")
    anchor=coarse[context.variable]
    if (field.time.values!=anchor.time.values or
            any(not field.attrs.get(k) or field.attrs[k]!=anchor.attrs.get(k)
                for k in ("physical_variable","physical_definition","units"))):
        raise SchemaError("Centre source and separately measured coarse cells must describe the same actual UTC, quantity and units")
    p[BOUND]=dict(method=method,epoch=str(field.time.values.astype("datetime64[ns]")),origins=identities,coarse=_identity(coarse))
    return replace(ready,parameters=p)


def bound_coarse(context):
    proof=context.parameters.get(BOUND)
    if proof is None:
        return False
    previous=context.sources[0].history
    if (not previous or previous[-1].method!=proof.get("method")
            or previous[-1].parameters.get(RECEIPT)!=proof):
        raise SchemaError("Measured coarse solve requires the actual live centre fit record")
    return True


def after(context,result,stage):
    phase,method,remap=stage
    ds=result.data.dataset
    f=ds[context.variable]
    report=dict(result.report)
    if phase=="centre":
        proof=context.parameters[BOUND]
        source=context.sources[0].dataset
        if method==EDK:
            if not report.get("parent_numeric_values_used") or report.get("parent_input_role")!="numeric_external_drift":
                raise SchemaError("EDK prior must actually use original live numeric drift")
            # The raw EDK kernel does not stamp unselected UTC. The verified
            # original surface and station epochs are identical before fitting.
            ds=ds.assign_coords(time=source.time).drop_vars("uncertainty",errors="ignore")
            f=ds[context.variable]
        if method==NATURAL:
            from .gp_observation_interpolation_parent import RECEIPT as STATIONS
            if not report.get(STATIONS) or report.get("outside_station_hull_fraction")!=0. or report.get("dropped_records")!=0:
                raise SchemaError("Natural Neighbor prior needs actual independent in-hull original fitted centres")
        if method==REGRESSION:
            from hashlib import sha256
            from .gp_observation_interpolation_parent import RECEIPT as STATION_FIT

            fit=report.get(STATION_FIT) or {}
            if (report.get("verified_observation_epoch")!=str(f.time.values)
                    or report.get("auxiliary_used") is not True or report.get("test_used_for_fitting") is not False
                    or not fit.get("station_keys") or fit.get("regression_elevation_fingerprint")!=sha256(proof["origins"][2].encode()).hexdigest()):
                raise SchemaError("Area soft prior requires actual Regression Kriging with its independent measured stations and geographic elevation, not a replacement")
        if method==ORDINARY and (report.get("boundary_extended_pixels")!=0 or
                report.get("conditional_kriging_variance_not_total_error") is not True):
            raise SchemaError("Raster Ordinary prior needs actual bounded in-domain original centre estimates")
        if method==RESIDUAL and (not report.get("background_parent_used") or
                not report.get("measured_observation_parent_used") or report.get("observation_epochs")!=1):
            raise SchemaError("Residual prior requires actual same-UTC background and measured station values")
        if (not surface(ds,f) or f.attrs.get("spatial_semantics") not in {"point_estimate","grid_estimate"}
                or f.time.values!=source.time.values or any(not np.array_equal(ds[k],w) for k,w in (
                    ("lat",context.target_lat),("lon",context.target_lon)))):
            raise SchemaError("Actual A produced missing/outside centres, incorrect coordinates or no verified original UTC")
        mark=dict(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,source_role="model_estimate",
                  ecodata_resource_provenance="model_estimate")
        ds.attrs.update(mark)
        f.attrs.update(mark)
        report[RECEIPT]=proof
    elif phase=="project":
        if (not report.get("original_coarse_measured_area_used") or not report.get(OUT) or
                f.attrs.get("areal_support_status")!=ESTIMATED):
            raise SchemaError("Estimated fine cells lack the actual measured area solution receipt")
    else:
        in_field=context.sources[0].dataset
        target=context.parameters["target_grid"]
        expected=_area_op(in_field,target)@in_field[context.variable].values.ravel()
        if (not surface(ds,f) or not np.array_equal(ds.time,in_field.time)
                or any(not np.array_equal(ds[k],target[k]) for k in ("lat","lon"))
                or not np.allclose(f.values.ravel(),expected,rtol=0,atol=1e-8)):
            raise SchemaError("Final conservative output must match explicit spherical overlap of the live constrained estimated cell means")
        for axis in ("lat","lon"):
            name=target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
            ds[name]=target[name].variable
            ds[axis].attrs.update(target[axis].attrs,bounds=name)
        report.update(actual_conservative_remap_of_anchored_estimated_areas=True,separate_original_coarse_measurements=True)
    h=result.data.history
    if h and h[-1].method==result.algorithm_id:
        h=(*h[:-1],replace(h[-1],parameters={**h[-1].parameters,**report}))
    else:
        h=(*h,TransformRecord(result.algorithm_id,report,context.sources[0].dataset[context.variable].size,f.size))
    return replace(result,data=EcoDataBundle(ds,h),report=report)
