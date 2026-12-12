"""One actual nonnegative pollutant native cube with full earlier monthly ratio."""
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, _selection_context
from .station_rf_edk_epoch import _fingerprint
from .workflow_station_ports import MEASURED

A="bias.prior_series_monthly_ratio"
B="fusion.station_rf_background"
KEY="_verified_original_prior_monthly_before_background_rf"
RECEIPT="verified_original_monthly_ratios_before_background_rf"
MODEL={"simulation","forecast","model_estimate","historical_simulation"}


def attest(context,source,state):
    if context.parameters.get(KEY) is not True:
        return {}
    v=context.variable;app=source.get(v)
    data=context.parameters.get("prior_resources") or {}
    archive=data.get("historical_simulation");ref=data.get("training_reference")
    states=("time_bounds","time_bnds","split","partition","validation_role","data_role","data_split")
    quantities={"pm25_mass_concentration","surface_mass_concentration_pm25","pm2p5_mass_concentration"}
    if (not all(isinstance(ds,xr.Dataset) and v in ds for ds in (source,archive,ref))
            or any(_protected(ds.attrs,ds[v].attrs) or set(states)&set(ds.variables) for ds in (source,archive,ref))
            or source.attrs.get("source_role") not in MODEL or archive.attrs.get("source_role") not in MODEL
            or ref.attrs.get("source_role") not in MEASURED
            or archive.attrs.get("split")!="train" or ref.attrs.get("split")!="train"
            or not _identity(source) or _identity(archive)!=_identity(source)
            or not _identity(ref) or _identity(ref)==_identity(source)
            or state.attrs.get("state_update_mode") or _identity(source)!=str(state.attrs.get("calibration_source_id","")).strip().casefold()):
        raise SchemaError("Monthly ratio RF needs protected-free original modeled and separate earlier measured archive, without opaque or concurrent state")
    if (app.dims!=("time","lat","lon") or len(app.time)!=1 or app.size>4096
            or app.attrs.get("physical_variable") not in quantities or app.attrs.get("units")!="ug m-3"
            or state.attrs.get("unit")!=app.attrs.get("units")
            or app.attrs.get("spatial_semantics")!="grid_estimate" or app.attrs.get("temporal_semantics")!="instantaneous"):
        raise SchemaError("Monthly ratio RF is verified for one native UTC PM2.5 modeled centre prediction and explicit same-unit state")
    for ds in (source,archive,ref):
        field=ds[v]
        if (field.dims!=app.dims or set(field.coords)!=set(field.dims) or ds.attrs.get("crs")!="EPSG:4326"
                or field.size>2_000_000 or field.time.dtype.kind!="M" or np.isnat(field.time.values).any()
                or not _utc_declared(ds,field) or field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
                or any(field.attrs.get(k)!=app.attrs.get(k) for k in ("units","physical_variable","spatial_semantics","temporal_semantics"))
                or any(not np.array_equal(field[k],app[k]) for k in ("lat","lon"))
                or not np.isfinite(field.values).all() or np.any(field.values<0.)):
            raise SchemaError("Monthly ratio RF requires complete same-unit finite nonnegative physically co-supported earlier original model/reference")
    dates=pd.DatetimeIndex(archive.time.values)
    if (len(dates) not in (365,366) or not dates.equals(pd.date_range(dates[0],periods=len(dates),freq="D"))
            or (dates[0].month,dates[0].day,dates[-1].month,dates[-1].day)!=(1,1,12,31) or dates[-1].year!=dates[0].year
            or not np.array_equal(archive.time,ref.time)
            or pd.Timestamp(state.attrs.get("training_end"))!=dates[-1] or dates[-1]>=pd.Timestamp(app.time.values[0])
            or dates[0].time()!=pd.Timestamp(app.time.values[0]).time()):
        raise SchemaError("Monthly ratio RF needs one complete earlier paired UTC calendar year at the actual application hour")
    predicted=archive[v].groupby("time.month").mean(("time","lat","lon"))
    observed=ref[v].groupby("time.month").mean(("time","lat","lon"))
    ratio=state.monthly_ratio
    if (ratio.dims!=("month",) or not np.array_equal(ratio.month,np.arange(1,13))
            or not np.all(predicted.values>0.) or not np.all(ratio.values>0.)
            or not np.allclose(ratio.values, (observed/predicted).values,rtol=1.e-10,atol=1.e-10)):
        raise SchemaError("Monthly ratio RF coefficients must equal the actual independent earlier monthly paired means")
    return {RECEIPT:dict(model=_fingerprint(source),reference=_fingerprint(ref),
                         utc=str(app.time.values[0]),earlier_days=len(dates),all_months_verified=True)}


def plane(context):
    bundle,=context.sources;ds=bundle.dataset;f=ds.get(context.variable)
    history=bundle.history;event=history[-1] if history else None
    proof=event.parameters.get(RECEIPT) if event and event.method==A else None
    obs=_fingerprint(context.observations)
    if (not proof or f is None or f.dims!=("time","lat","lon") or len(f.time)!=1
            or proof["utc"]!=str(f.time.values[0]) or proof["model"]!=_fingerprint(ds)
            or not obs or len({obs,proof["model"],proof["reference"]})!=3
            or ds.attrs.get("calibration_signature")!="prior_series_monthly_ratio"):
        raise SchemaError("Background RF requires the live actual monthly fit, independent earlier calibrators and separate current stations")
    return _selection_context(context)
