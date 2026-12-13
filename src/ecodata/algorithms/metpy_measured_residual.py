"""Scoped surface measured residual fits, not simulated measurements."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.io.structures import table_dataset, table_frame
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .pressure_plane import _utc_snapshot
from .workflow_station_ports import checked_observation_parent
from .live_station_residual_surface import CRESSMAN, LINEAR, NATIVE_EDGES, checked_plane
from .station_live_drift import UNIVERSAL, REGRESSION, BARNES, MODE, TOKEN as DRIFT, MARK
from . import native_clip_cressman,native_calibrated_linear

B="station.metpy_natural_neighbor"
REG="station.pykrige_regression"
UNITS="units.harmonize"
PRIMARY="fusion.primary_weighted_mean"
MEAN="spatial.xarray_mean"
NEAREST="spatial.nearest"
ORDINARY="station.pykrige_ordinary"
EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
PARENTS={REG,UNITS,PRIMARY,MEAN,NEAREST}
RESOURCE="metpy_independent_background_observations"
KEY="_executor_natural_neighbor_residual_roots"
BOUND="_verified_natural_neighbor_measured_background"
CONVENTIONAL_REGRESSION="_executor_conventional_observed_regression"
TOKEN=object()
RESULT_TARGET="metpy_residual_target_grid"
ORDINARY_RESOURCE="ordinary_independent_background_observations"
ORDINARY_TARGET="ordinary_residual_target_grid"
SCOPES={
    B:(PARENTS|NATIVE_EDGES[B],RESOURCE,RESULT_TARGET),
    ORDINARY:({NEAREST,EQM,DQM}|NATIVE_EDGES[ORDINARY],ORDINARY_RESOURCE,ORDINARY_TARGET),
    LINEAR:(NATIVE_EDGES[LINEAR]|native_calibrated_linear.PRODUCERS,RESOURCE,RESULT_TARGET),
    CRESSMAN:(NATIVE_EDGES[CRESSMAN]|{native_clip_cressman.A},RESOURCE,RESULT_TARGET),
    BARNES:(NATIVE_EDGES[BARNES],RESOURCE,RESULT_TARGET),
    UNIVERSAL:(NATIVE_EDGES[UNIVERSAL],RESOURCE,RESULT_TARGET),
    REGRESSION:(NATIVE_EDGES[REGRESSION],RESOURCE,RESULT_TARGET),
}


def conventional_regression(records,row,context):
    """Recognize the existing direct fit by its actual, separate fit inputs."""
    return (row["operation"]==REGRESSION and len(row["parents"])==1
            and records[row["parents"][0]]["operation"]=="source"
            and context.observations is not None and bool(context.auxiliaries))


def original_roots(records,row,context):
    parents,resource,_=SCOPES[row["operation"]]
    if context.parameters.get(resource) is None or len(row["parents"])!=1:
        return None
    parent=records[row["parents"][0]]
    if parent["operation"] not in parents or not parent["parents"]:
        return None
    roots=[records[i] for i in parent["parents"]]
    if any(p["operation"]!="source" for p in roots):
        return None
    ids=tuple(int(p["parameters"]["source"][6:]) for p in roots)
    from .c13_coarse_station_background import A as coarse_a, originals as coarse_originals

    if parent["operation"]==coarse_a:
        if (len(ids)!=1 or parent.get("parameters") or context.sources[ids[0]].history
                or context.observations is not None or context.parameters.get(SCOPES[row["operation"]][2]) is None
                or any(not np.array_equal(context.sources[ids[0]].dataset[k],x)
                       for k,x in (("lat",context.target_lat),("lon",context.target_lon)))):
            raise SchemaError("Scoped coarse-to-station needs one unchanged original fine grid and two independently verified station ports")
        measured=_checked(context.parameters[resource])
        coarse_originals(context,context.sources[ids[0]].dataset,_identity(measured))
    return ids


def _field(ds,v):
    f=ds.get(v)
    if (f is None or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"}
            or f.dtype.kind not in "fi" or f.size>65_536 or min(f.shape)<3
            or not np.isfinite(f).all() or ds.attrs.get("crs")!="EPSG:4326"
            or not _identity(ds) or _protected(ds.attrs,f.attrs,f.time.attrs)
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or not all(f.attrs.get(k) for k in ("physical_variable","units"))
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or (f.attrs.get("source_role") or ds.attrs.get("source_role")) not in
                {"model_estimate","simulation","forecast"}
            or {"time_bounds","time_bnds"}&set(ds.variables) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")):
        raise SchemaError("Natural-neighbor residual mode requires actual finite surface model-centre values at one UTC, not other layers, held data, or areal observations")
    for role in _ROLE_LABELS:
        if role in ds and role!=v:
            labels=ds[role]
            if labels.size>65_536 or np.isin(np.char.lower(np.char.strip(labels.values.astype(str))),
                                              list(_PROTECTED)).any():
                raise SchemaError("Station residual excludes protected model data")
    _utc_snapshot(ds,f)
    for axis,lim in (("lat",90),("lon",180)):
        x=f[axis].values
        if x.dtype.kind not in "iuf" or not np.isfinite(x).all() or not np.all(np.diff(x)>0) or np.max(abs(x))>lim:
            raise SchemaError("Natural-neighbor residual mode needs increasing physical WGS84 axes")
    return f


def _checked(q):
    if isinstance(q,pd.DataFrame):
        attrs=dict(q.attrs)
        if "time" in q and isinstance(q.time.dtype,pd.DatetimeTZDtype):
            q=q.assign(time=q.time.map(lambda t:t.isoformat()))
        q=table_dataset(q,crs=attrs.get("crs")).assign_attrs(attrs)
    if (not isinstance(q,xr.Dataset) or not _identity(q) or "value" not in q or not 5<=q.value.size<=250
            or _protected(q.attrs,q.value.attrs)
            or {"pressure","height","elevation_unit","z","pressure_unit"}&set(q.variables)):
        raise SchemaError("Natural-neighbor residual mode requires independent original measured surface stations")
    for name in _ROLE_LABELS:
        if name in q and np.isin(np.char.lower(np.char.strip(q[name].values.astype(str))),list(_PROTECTED)).any():
            raise SchemaError("Natural-neighbor residual mode excludes protected stations")
    role=checked_observation_parent(q,field_metadata={})
    from pyproj import CRS
    if not CRS.from_user_input(role.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True):
        raise SchemaError("Natural-neighbor residual station data must declare WGS84")
    rows=table_frame(role)
    rows.attrs.update(role.attrs)
    if (len(rows)!=q.value.size or rows.duplicated(["latitude","longitude"]).any()
            or rows.station_id.astype(str).str.casefold().duplicated().any()):
        raise SchemaError("Natural-neighbor residual needs all valid unique development stations")
    return rows


def _verified_native_samples(original, result, producer):
    if (any(result.attrs[key]!=original.attrs[key] for key in ("units","physical_variable"))
            or not np.array_equal(result.time,original.time)
            or any(float(result[a].min())<float(original[a].min())
                   or float(result[a].max())>float(original[a].max()) for a in ("lat","lon"))
            or all(np.array_equal(original[a],result[a]) for a in ("lat","lon"))):
        raise SchemaError("Station residual fitted background needs distinct actual in-domain source geometry, the same quantity and UTC")
    if producer==NEAREST:
        expected=original.sel(lat=result.lat,lon=result.lon,method="nearest").values
    else:
        lengths=[]
        for axis in ("lat","lon"):
            x=original[axis].values;q=result[axis].values
            n,left=divmod(len(x),len(q))
            if (left or n<2 or not np.allclose(np.diff(x),x[1]-x[0],rtol=0,atol=1e-10)
                    or not np.allclose(x.reshape(-1,n).mean(axis=1),q,rtol=0,atol=1e-10)):
                raise SchemaError("Station residual model mean requires complete regular native centre blocks, not partial unverified area")
            lengths.append(n)
        expected=original.values.reshape(result.sizes["lat"],lengths[0],
                                         result.sizes["lon"],lengths[1]).mean((1,3))
    if not np.allclose(expected,result.values,atol=1e-10,rtol=0):
        raise SchemaError("Station residual needs the actual live model centre values, not a detached or inconsistent prior")


def bind(context,parent,originals,*,consumer=B):
    parents,resource,target_role=SCOPES[consumer]
    option=context.parameters.get(resource)
    clean={**context.parameters,BOUND:None,MODE:None}
    if option is None:
        return replace(context,parameters=clean)
    op=parent.get("algorithm")
    if op not in parents or not originals or context.validation_reference is not None:
        raise SchemaError("Station residual mode requires a supported actual live background in this graph")
    native=op in NATIVE_EDGES.get(consumer,())
    if op==native_clip_cressman.A and consumer==CRESSMAN:
        if (len(originals)!=1 or context.parameters.get(target_role) is None
                or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")):
            raise SchemaError("Clipped model Cressman residual requires its independently approved geometry and scope")
        context,selected=native_clip_cressman.check(originals[0],context,parent)
        originals=(selected,)
    if op in {EQM,DQM}:
        from .dqm_edk_epoch import scoped as checked_eqm_snapshot

        if (consumer!=ORDINARY or len(originals)!=1 or context.observations is not None
                or context.auxiliaries or context.parameters.get(target_role) is None
                or originals[0].get(context.variable) is None
                or originals[0][context.variable].dims!=("time","lat","lon")
                or originals[0].sizes["time"]!=1):
            raise SchemaError("EQM to Ordinary needs its actual one-epoch forecast and separate current measured residual and geometry")
        # Same original one-epoch validation as another real residual route.
        # This does NOT turn the corrected model into measured station values.
        checked_clock,epoch=checked_eqm_snapshot(replace(context,observations=option))
        if epoch is None or any(not np.array_equal(checked_clock.sources[0].dataset[k],
                originals[0].isel(time=0)[k]) for k in ("lat","lon","time")):
            raise SchemaError("EQM Ordinary residual requires the original verified native grid and UTC")
        if op==DQM:
            from .station_dqm_ordinary_prior import checked_prior

            checked_prior(context,originals[0],_checked(option),parent.get("report") or {})
        context=replace(context,sources=checked_clock.sources)
        originals=(originals[0].isel(time=0),)
    from .station_more_verified_backgrounds import RESIDUAL
    if native and (len(originals)!=(2 if op==RESIDUAL else 1) or context.auxiliaries or (context.observations is not None and op!=UNIVERSAL)
            or context.parameters.get(target_role) is None):
        raise SchemaError("Live measured residual requires one original modeled source, a separate approved geometry and only its verified independent measured cohort")
    if (consumer==ORDINARY or native) and (context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")):
        raise SchemaError("Ordinary station residual returns local residual variance, not total uncertainty")
    rows=_checked(option)
    if op in native_calibrated_linear.PRODUCERS:
        if consumer!=LINEAR or len(originals)!=1 or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty"):
            raise SchemaError("Measured Linear is the reviewed independent residual after live earlier calibration; no total uncertainty is estimated")
        context,selected=native_calibrated_linear.consume(context,originals[0],parent,rows,context.parameters.get(target_role))
        originals=(selected,)
    if native:
        context=checked_plane(context,parent,originals[0],rows,originals[1] if op==RESIDUAL else None)
    raw=context.sources[0].dataset
    f=_field(raw,context.variable)
    if (set(rows.variable)!={f.attrs["physical_variable"]} or set(rows.unit)!={f.attrs["units"]}
            or not pd.to_datetime(rows.time).eq(pd.Timestamp(f.time.values)).all()):
        raise SchemaError("Natural-neighbor residual measured rows must match actual variable, unit and UTC")
    ids={_identity(x) for x in originals}
    if len(ids)!=len(originals) or "" in ids or _identity(rows) in ids|{_identity(raw)}:
        raise SchemaError("Natural-neighbor residual measured observations must be independent from all A originals")
    receipt=parent.get("report") or {}
    if op==REG:
        from .gp_observation_interpolation_parent import RECEIPT, RESOURCE as GP_RESOURCE, scope
        if len(originals)!=1 or not receipt.get(RECEIPT):
            raise SchemaError("Natural-neighbor needs A's actual original Regression Kriging training stations and static elevation checks")
        local,_=scope(replace(context,parameters={**context.parameters,GP_RESOURCE:option}))
        # The same verified disjoint cohort is used below to calculate residuals.
        rows=local.observations
    elif not native:
        if context.auxiliaries:
            raise SchemaError("Natural-neighbor residual mode does not accept substituting other unverified covariates")
        for src in originals:
            g=_field(src,context.variable)
            if op in {MEAN,NEAREST}:
                if len(originals)!=1:
                    raise SchemaError("Station residual needs the one actual original model")
                _verified_native_samples(g,f,op)
            elif (g.attrs.get("physical_variable")!=f.attrs["physical_variable"]
                    or not all(np.array_equal(g[k],f[k]) for k in ("lat","lon","time"))):
                raise SchemaError("Natural-neighbor residual requires A's same actual original model grids and clock")
        if op==PRIMARY:
            from .quality_declared_primary import RECEIPT

            if ids!={a.strip().casefold() for a in receipt.get(RECEIPT,())} or len(ids)<2:
                raise SchemaError("Natural-neighbor residual needs A's actual separate weighted model inputs")
        elif op==UNITS and (len(ids)!=1 or parent.get("verified_unit_conversion")!=f.attrs["units"]
              or receipt.get("to_unit")!=f.attrs["units"] or receipt.get("from_unit")==f.attrs["units"]):
            raise SchemaError("Natural-neighbor residual needs A's actual dimensional conversion, not unchanged labels")
    if context.parameters.get("paired_target") or context.parameters.get("station_interpolation_target_grid") is not None:
        raise SchemaError("Scoped natural-neighbor residual uses explicit approved rectilinear target centres")
    approved=context.parameters.get(target_role)
    target=approved if approved is not None else context.parameters.get("target_grid")
    if target is not None and (not isinstance(target,xr.Dataset) or target.data_vars
          or target.attrs.get("crs")!="EPSG:4326" or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"})
          or _protected(target.attrs) or ("time" in target and (
                target.time.ndim or target.time.dtype.kind!="M" or target.time.values!=f.time.values))):
        raise SchemaError("Natural-neighbor residual needs same-UTC non-scoring target geometry only")
    if approved is not None:
        if native and (not _protected_native_target(target,f) or
                all(np.array_equal(target[a], f[a]) for a in ("lat","lon"))):
            raise SchemaError("Live measured residual requires distinct supported WGS84 target centres at the independent UTC instant")
        if not _identity(target) or _identity(target) in ids|{_identity(raw),_identity(rows)}:
            raise SchemaError("Natural-neighbor residual final geometry must be a distinct approved resource")
        context=replace(context,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values))
        clean={**clean,"target_grid":target}
    for axis,name,q in (("lat","latitude",context.target_lat),("lon","longitude",context.target_lon)):
        if target is not None:q=target[axis].values
        a=np.asarray(q)
        x=f[axis].values
        if (a.ndim!=1 or a.dtype.kind not in "iuf" or not 2<=a.size<=256 or not np.isfinite(a).all()
              or not np.all(np.diff(a)>0) or a[0]<x[0] or a[-1]>x[-1]
              or not rows[name].between(x[0],x[-1]).all()):
            raise SchemaError("Natural-neighbor residual target and measured sites need actual native coverage without extrapolation")
    donor=f.interp(lat=xr.DataArray(rows.latitude.values,dims="station"),
                   lon=xr.DataArray(rows.longitude.values,dims="station"))
    if not np.isfinite(donor).all():
        raise SchemaError("Natural-neighbor residual needs finite live A support at every measured station")
    rows=rows.copy(deep=True)
    if consumer in {UNIVERSAL,REGRESSION}:
        if f.attrs.get("data_kind")!="continuous":
            raise SchemaError("Live numeric model drift needs continuous physical semantics")
        drift=f.reset_coords(drop=True).to_dataset().assign_attrs(crs="EPSG:4326")
        return replace(context,observations=rows,auxiliaries=(drift,),
                       parameters={**clean,"observation_crs":"EPSG:4326",MODE:DRIFT,MARK:op})
    rows["value"]=rows.value.to_numpy()-donor.values
    rows.attrs.update(time_basis="UTC",temporal_semantics="instantaneous")
    return replace(context,observations=rows,auxiliaries=(),
                   parameters={**clean,"observation_crs":"EPSG:4326",BOUND:(TOKEN,op)})


def _protected_native_target(g,f):
    from .raster_reconstruction_task import _utc_declared

    return (g.attrs.get("source_role")=="target_geometry"
            and str(g.attrs.get("dataset_split","")).strip().casefold() not in _PROTECTED
            and str(g.attrs.get("protected","")).strip().casefold() not in {"true","1","yes"}
            and not _protected(*(x.attrs for x in g.coords.values()))
            and "time" in g.coords and g.time.values==f.time.values and _utc_declared(g,g.time)
            and not g.time.encoding.get("bounds") and not g.time.attrs.get("bounds"))
