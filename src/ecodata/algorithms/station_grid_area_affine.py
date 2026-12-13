"""Verify the genuinely separate old areal fit before predicting new station days."""
import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity, _protected, _ROLE_LABELS
from .prior_graph_replay import _center_bounds
from .quality_aware import fit_affine_source
from .station_grid_fusion import _daily, canonical_daily_bounds, declared_utc_day

A="bias.prior_series_affine"
B="fusion.station_grid_affine"
MONTHLY_CONSUMER="fusion.station_grid_monthly_ratio"
CONSUMERS={B,"fusion.station_grid_ratio",MONTHLY_CONSUMER}
MODEL="area_affine_original_model"
MEASURED="area_affine_independent_reference"
SCOPE="strictly_earlier_native_areal_affine"
_TRAINVAL={"train","training","development"}
_MODEL={"simulation","model_estimate","forecast","historical_simulation","model"}


def verify_fixed_area_affine(state,raw,older_grid,gauge,older_gauge,variable):
    """Recover exact first-fit coefficients from earlier actual original values.

    This is for model-cell spatial correction followed by a reference-trained
    station estimate used only at missing days, never chaining two raw biases.
    """
    if (not isinstance(state,xr.Dataset) or state.attrs.get("fit_scope")!=SCOPE or MODEL not in state
            or MEASURED not in state or state.attrs.get("unit")!="mm/day" or _protected(state.attrs)
            or state.attrs.get("split") not in _TRAINVAL or state.attrs.get("state_update_mode")
            or (set(_ROLE_LABELS) & set(state.data_vars)) or not all(
                n in state and state[n].ndim==0 and np.isfinite(state[n]) for n in ("affine_slope","affine_intercept"))):
        raise ValueError("Station affine replay needs actual independent earlier areal calibration pairs, not opaque fitted coefficients")
    a,b = state[MODEL],state[MEASURED]
    origin,source,truth,gauge_id,gauge_prior=map(_identity,(raw,a,b,gauge,older_gauge))
    if (not origin or source!=origin or _identity(older_grid)!=origin or not truth or not gauge_id
            or gauge_prior!=gauge_id or len({origin,truth,gauge_id})!=3
            or state.attrs.get("calibration_source_id")!=raw.attrs.get("source_id")
            or raw.attrs.get("source_role") not in _MODEL or a.attrs.get("source_role") not in _MODEL
            or b.attrs.get("source_role") not in {"measured","observations"}
            or any(field.attrs.get("split") not in _TRAINVAL or _protected(field.attrs) for field in (a,b))):
        raise ValueError("Station affine replay must start from independently identified actual independent earlier areal model and reference, never the target gauge or held labels")
    keys=("units","physical_variable","physical_definition","temporal_semantics","spatial_semantics")
    contract=tuple(raw[variable].attrs.get(k) for k in keys)
    if (contract[:2]!=("mm/day","precipitation_amount") or not contract[2] or contract[3:]!=("accumulation","cell_mean") or
            not all(x.dims==("time","lat","lon") and x.sizes["time"]>=20 and x.size<=250_000
                    and min(x.shape[1:])>=2 and tuple(x.attrs.get(k) for k in keys)==contract for x in (a,b))):
        raise ValueError("First affine fit must describe actual daily rainfall cell means, not point estimates")
    fit=canonical_daily_bounds(state)
    _daily(fit,MODEL)
    _daily(fit,MEASURED)
    declared_utc_day(fit,MODEL)
    declared_utc_day(fit,MEASURED)
    ends=pd.to_datetime(state.attrs.get("training_end"),errors="coerce")
    if (pd.isna(ends) or ends.tzinfo is not None or ends!=pd.Timestamp(fit.time.values[-1])
            or fit.time_bounds.values[-1,1]>=older_grid.time_bounds.values[0,0]):
        raise ValueError("The first areal fit must be strictly before both station training and live rainfall windows")
    for axis in ("lat","lon"):
        def real_bounds(ds):
            name=(ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")) if axis in ds.coords else None
            if not name or name not in ds:
                raise ValueError("Areally trained affine replay requires explicit checked cell bounds")
            return _center_bounds(ds,axis)
        expected=real_bounds(raw)
        for ds in (fit,older_grid):
            if not np.array_equal(raw[axis],ds[axis]) or not np.allclose(real_bounds(ds),expected,atol=1e-9,rtol=0):
                raise ValueError("Earlier areal affine fit requires the same immutable grid cell bounds")
    values=(a.values.ravel(),b.values.ravel())
    if not all(np.isfinite(x).all() for x in values) or np.ptp(values[0])<=1e-8:
        raise ValueError("Independent earlier areal affine needs complete, identifiable paired grid values")
    expected=fit_affine_source(*values)
    state_coeffs=(float(state.affine_slope),float(state.affine_intercept))
    if state_coeffs[0]<=0 or not np.allclose(state_coeffs,expected,atol=1e-10,rtol=1e-10):
        raise ValueError("Retained affine coefficients disagree with the real earlier paired area calibration")
    return dict(prior_paired_cells=a.size,first_fit_held_or_gauge_used=False,
                distinct_areal_model_and_reference_and_station=True,strictly_earlier=True,
                area_reference_id=truth,station_reference_id=gauge_id)


def verify_live_affine_field(raw,output,variable,state,*,nonnegative=False):
    """Compare the live scope against the actual unmodified values and fixed fit."""
    src,out=raw[variable],output[variable]
    expected=src.values*float(state.affine_slope)+float(state.affine_intercept)
    clipped=int(np.count_nonzero(expected<0.))
    if nonnegative:
        expected=np.maximum(expected,0.)
    if (not np.isfinite(expected).all() or (expected<0.).any() or
            src.dims!=out.dims or any(not np.array_equal(src[dim],out[dim]) for dim in src.dims)
            or not np.allclose(expected,out.values,atol=1e-10,rtol=1e-10)
            or not np.array_equal(raw.time_bounds,output.time_bounds)
            or output.attrs.get("calibration_signature")!="prior_series_affine"
            or not _identity(output) or _identity(output)!=_identity(raw)):
        raise ValueError("Actual area affine values do not match the same independently retained fit on the native source")
    return clipped
