"""A verified original true-area QP fit can be a second forest's live model predictor."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import grid_edges
from .station_rf_edk_epoch import _fingerprint
from .workflow_station_ports import MEASURED

QP="downscale.qp"
KEY="_executor_qp_spherical_before_selected_joint"
RECEIPT="_verified_original_area_and_QP_fit_before_selected_joint"


def prepare(context):
    if context.parameters.get(KEY) is not True:
        return context,None
    return prepare_original_area(context, label="QP before the selected forest")


def prepare_original_area(context, *, label):
    from .station_rf_model_feature import _checked_raw_station

    bundle,=context.sources
    area=bundle.dataset
    v=context.variable
    f=area.get(v)
    raw=context.observations
    target=context.parameters.get("target_grid")
    identities=(_identity(area),_identity(raw),_identity(target)) if isinstance(target,xr.Dataset) and isinstance(raw,pd.DataFrame) else ()
    if (f is None or f.dims!=("time","lat","lon") or not len(f.time) or f.sizes["time"]>16
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.time.attrs.get("bounds")
            or f.time.encoding.get("bounds") or "time_bounds" in area or "time_bnds" in area
            or not all(identities) or len(set(identities))!=3 or bundle.history
            or context.validation_reference is not None or not isinstance(raw,pd.DataFrame)
            or (f<0).any() or context.parameters.get("solver","OSQP")!="OSQP"
            or any(not isinstance(f.attrs.get(k),str) or not f.attrs[k] for k in ("units","physical_variable"))):
        raise SchemaError(f"{label} needs separate original supported UTC areas, station fit and bounded fine grid, not a centre substitute")
    bases={str(raw.attrs.get(k)).strip().casefold() for k in ("time_basis","timezone") if raw.attrs.get(k)}
    if not bases or not bases<={"utc","z","etc/utc","+00:00"}:
        raise SchemaError(f"{label} needs actual independently declared UTC station anchors")
    plan=verified_area(context,{_identity(area)},raw=True)
    clock=pd.to_datetime(raw.time,utc=True,errors="coerce")
    if clock.isna().any() or set(clock.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"))!=set(f.time.values.astype("datetime64[ns]")):
        raise SchemaError(f"{label} requires direct original station fits on every native model UTC")
    keys=set()
    for t,group in raw.groupby(clock):
        group.attrs.update(raw.attrs)
        if not _checked_raw_station(group,f):
            raise SchemaError(f"{label} excludes protected or invalid original fitter rows")
        keys.update(cohort_receipt(context,group)["station_keys"])
    return replace(context,parameters={**context.parameters,AREA_PLAN:plan}),dict(
        source_identities=sorted(_fingerprint(x) for x in (area,raw,target)), used_station_keys=sorted(keys),
        original_epochs=[str(t) for t in f.time.values])


def verify_before_forest(context,event):
    from .station_rf_model_feature import JOINT_OBS,JOINT_WEATHER,_checked_raw_station

    source=context.sources[0].dataset
    f=source[context.variable]
    fit=event.parameters[RECEIPT]
    target=context.parameters.get("target_grid")
    raw=context.parameters.get(JOINT_OBS)
    cov=context.parameters.get(JOINT_WEATHER)
    ids=set(fit["source_identities"])
    if (event.method not in {"downscale.constrained_baseline","downscale.peak_aware","downscale.adaptive_smoothing","downscale.adaptive_peak_constraint"}
            or event.parameters.get("solver")!="OSQP" or set(event.parameters.get("solver_statuses",()))!={"optimal"}
            or source.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
            or not np.isfinite(source.attrs.get("coarse_consistency_max_abs_error",np.inf))
            or source.attrs["coarse_consistency_max_abs_error"]>1e-5
            or str(f.time.values[0]) not in fit["original_epochs"]
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="cell_mean"
            or _fingerprint(source) not in ids or not isinstance(target,xr.Dataset) or _fingerprint(target) not in ids
            or not _checked_raw_station(raw,f) or _fingerprint(raw) in ids
            or not isinstance(cov,xr.Dataset) or not _fingerprint(cov) or _fingerprint(cov) in ids|{_fingerprint(raw)}
            or set(cohort_receipt(context,raw)["station_keys"]) & set(fit["used_station_keys"])
            or context.validation_reference is not None
            or not pd.to_datetime(raw.time,utc=True,errors="coerce").eq(pd.Timestamp(f.time.values[0]).tz_localize("UTC")).all()):
        raise SchemaError("Selected QP-to-joint RF needs converged actual area-model values and entirely separate original B weather and same-UTC stations")
    for axis in ("lat","lon"):
        k=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if (not k or k not in source or not np.array_equal(source[axis],target[axis])
                or not np.array_equal(grid_edges(source,axis),grid_edges(target,axis))):
            raise SchemaError("QP-to-joint RF needs exact actual bounded native target-cell geometry")
    return replace(context,observations=raw,auxiliaries=(cov,))
