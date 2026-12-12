"""The two reviewed calibrations must reject raw protected fit inputs before xsdba."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import MEASURED

SCALING="bias.xsdba_scaling"
QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"
SELECTED_PRIOR=frozenset({QDM,DQM})
JOINT="fusion.station_rf_joint"
BACKGROUND="fusion.station_rf_background"
KEY="_verified_native_prior_before_station_forest"
RECEIPT="verified_native_prior_before_station_forest"
PAIRS={(SCALING,JOINT),*((method,BACKGROUND) for method in SELECTED_PRIOR)}
MODES={"forecast","simulation","model_estimate","historical_simulation","model"}


def before_fit(context, method):
    """Inspect role/clock/space on the actual graph-bound arrays before any training."""
    params=context.parameters
    native=context.sources[0].dataset;v=context.variable;app=native.get(v)
    hist=params.get("historical_simulation");ref=params.get("training_reference")
    current=context.observations
    wx=context.auxiliaries[0] if len(context.auxiliaries)==1 else None
    arrays=(app,hist,ref)
    label="Verified native RF forecast fit"
    if (context.sources[0].history or not all(isinstance(a,xr.DataArray) for a in arrays)
            or any(_protected(x.attrs) for x in (native,*arrays))):
        raise SchemaError(label+" cannot train on protected, detached or missing archive data")
    for a in (native,*arrays):
        for k in _ROLE_LABELS:
            if k not in (a.coords if isinstance(a,xr.DataArray) else a.variables):
                continue
            flag=a[k]
            if (flag.size>2000000 or np.isin(np.char.lower(np.char.strip(flag.values.astype(str))),list(_PROTECTED)).any()):
                raise SchemaError(label+" cannot train on protected archive rows")
    names=[_identity(q) for q in (native,ref,current) if q is not None]
    if wx is not None:
        names.append(_identity(wx))
    if (len(names)!=(4 if method==SCALING else 3)
            or not all(names) or len(set(names))!=len(names)
            or names[0]!=_identity(hist) or native.attrs.get("source_role") not in MODES
            or hist.attrs.get("source_role") not in MODES or ref.attrs.get("source_role") not in MEASURED
            or ref.attrs.get("split")!="train" or hist.attrs.get("split")!="train"):
        raise SchemaError(label+" needs separately identified original model, earlier measurement, and current measured/weather input")
    if (native.attrs.get("crs")!="EPSG:4326" or {"time_bounds","time_bnds"}&set(native.variables)
            or any(a.dims!=("time","lat","lon") for a in arrays) or (app.sizes["time"]!=1 if method==SCALING else not 2<=app.sizes["time"]<=128)
            or app.size>131072 or any(a.size>2_000_000 for a in (hist,ref))
            or not 20<=hist.sizes["time"]<=2048
            or not app.attrs.get("physical_variable") or not app.attrs.get("units")):
        raise SchemaError(label+" needs bounded actual UTC model centre application and actual earlier data")
    for a in arrays:
        if (set(a.coords)!={"time","lat","lon"} or a.time.dtype.kind!="M" or np.isnat(a.time.values).any()
                or not _utc_declared(native if a is app else a,a)
                or a.time.attrs.get("bounds") or a.time.encoding.get("bounds")
                or a.attrs.get("temporal_semantics")!="instantaneous"
                or any(a.attrs.get(k)!=app.attrs.get(k) for k in ("physical_variable","units"))
                or a.attrs.get("spatial_semantics")!="grid_estimate"
                or a.attrs.get("crs",native.attrs.get("crs") if a is app else None)!="EPSG:4326"
                or any(not np.array_equal(app[k],a[k]) for k in ("lat","lon"))
                or not a.time.to_index().is_unique or not a.time.to_index().is_monotonic_increasing
                or not np.isfinite(a.values).all()):
            raise SchemaError(label+" needs matching independent earlier finite UTC centre fields, CRS and physical units")
    if not ref.time.equals(hist.time) or not hist.time.values[-1]<app.time.values[0]:
        raise SchemaError(label+" historical measurement/model UTC labels must pair and end strictly before the application")

    if method==DQM:
        paired,applied=(a.time.values.astype("datetime64[ns]") for a in (hist,app))
        old_step=np.diff(paired)
        now_step=np.diff(applied)
        if (not np.all(old_step==old_step[0]) or not np.all(now_step==old_step[0])
                or (applied[0]-paired[0])%old_step[0]!=np.timedelta64(0,"ns")):
            raise SchemaError(label+" DQM needs the same actual UTC cadence and phase, not shifted labels")
