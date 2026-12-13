"""Verify the actual global monthly rain fit before bounded cubic estimates at native centres."""
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from .grid_gap_quantile_prior import verify_complete_earlier_rain_year
from .prior_graph_replay import _bounds, _training_only
from .raster_reconstruction_task import _utc_declared

METHOD="bias.prior_series_monthly_ratio"
MODEL={"forecast","simulation","model_estimate"}


def checked_monthly_bias(context, current):
    bundle,=context.sources
    event=bundle.history[-1] if bundle.history else None
    if event is None or event.method!=METHOD:
        return False
    var=context.variable
    if (current.attrs.get("calibration_signature")!="prior_series_monthly_ratio"
            or event.parameters.get("method")!="monthly_ratio"
            or event.parameters.get("fitted_on")!="Explicit prior state only"
            or event.parameters.get("reference_used") is not False
            or current.attrs.get("source_role") not in MODEL):
        raise ValueError("Bounded cubic needs an actually executed earlier-only monthly rain calibration, not a relabelled field")
    resources=context.parameters.get("prior_resources")
    proof=event.parameters
    if not isinstance(resources,dict):
        raise ValueError("Bounded cubic after monthly rain needs the original identified earlier datasets used to fit it")
    modeled, measured=(resources.get(k) for k in ("historical_simulation","training_reference"))
    if not all(isinstance(d,xr.Dataset) for d in (modeled,measured)):
        raise ValueError("Bounded cubic after monthly rain needs the original identified earlier datasets used to fit it")
    identity=current.attrs.get("source_id")
    if (not identity or modeled.attrs.get("source_id")!=identity or measured.attrs.get("source_id")==identity
            or modeled.attrs.get("source_role") not in MODEL or proof.get("prior_source_id")!=identity):
        raise ValueError("Bounded cubic after monthly rain needs independent earlier measured support and the original model identity")
    f=current[var]
    physical=("precipitation_amount", "accumulation", "mm/day", "grid_estimate")
    for role,d in (("historical_simulation",modeled),("training_reference",measured)):
        _training_only(d,var,role)
        z=d[var]
        if (z.dims!=f.dims or not _utc_declared(d,z)
                or not d.attrs.get("crs") or CRS.from_user_input(d.attrs["crs"])!=CRS.from_epsg(4326)
                or any(not z[k].equals(f[k]) for k in ("lat","lon"))
                or tuple(z.attrs.get(k) for k in ("physical_variable","temporal_semantics","units","spatial_semantics"))!=physical
                or not np.isfinite(z).all() or bool((z<0).any())):
            raise ValueError("Bounded cubic needs the actual earlier physical geometry and complete same-centre daily rain quantities")
    b=_bounds(modeled,var)
    if (b is None or not np.all(b[:,1]-b[:,0]==np.timedelta64(1,"D"))
            or not np.array_equal(b[1:,0],b[:-1,1]) or not np.array_equal(b[:,0],modeled.time.values)
            or not np.array_equal(b[:,0],b[:,0].astype("datetime64[D]"))
            or b[-1,1]>current.time.values[0]
            or pd.Timestamp(modeled.time.values[-1])!=pd.Timestamp(proof.get("training_end"))
            or not np.array_equal(modeled.time,measured.time)):
        raise ValueError("Bounded cubic after monthly calibration needs actual complete earlier native days, strictly separate from the application")
    verify_complete_earlier_rain_year(modeled,measured,var)
    left=modeled[var].groupby("time.month").sum(("time","lat","lon"))
    right=measured[var].groupby("time.month").sum(("time","lat","lon"))
    ratio=np.asarray(proof.get("global_monthly_ratios"),dtype=float)
    if (ratio.shape!=(12,) or not np.isfinite(ratio).all() or not np.array_equal(left.month,np.arange(1,13))
            or bool((left<=0).any()) or not np.allclose(ratio,right/left,rtol=1.e-12,atol=0.)):
        raise ValueError("Bounded cubic after monthly calibration needs the actual earlier global ratios, not stale or modified factors")
    return True
