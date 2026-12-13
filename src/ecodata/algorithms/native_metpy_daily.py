"""Repeat a station kernel on actual daily UTC cohorts, never blend station dates."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared
from .station_spatial_hourly_successor import _role_rows,compute

BARNES="station.metpy_barnes"
LINEAR="station.metpy_linear"
CRESSMAN="station.metpy_cressman"
QDM="bias.xsdba_qdm"
EXTREME="bias.xsdba_extreme"
DYNAMIC="bias.dynamic_regime"
SCALING="bias.xsdba_scaling"
ORDINARY="station.pykrige_ordinary"
FIT_METHODS={QDM,EXTREME,DYNAMIC,SCALING}
STATS="temporal.xclim_statistics"
SERIES="constraint.series_nonnegative"
RASTER="raster_task.nonnegative"
STAGE="_executor_native_daily_metpy_stage"
RECEIPT="verified_native_daily_metpy"
PRIOR="_verified_same_linear_station_replay"
EARLIER="historical_station_observations"
PAIRS={(BARNES,STATS),(CRESSMAN,STATS),(BARNES,SERIES),(LINEAR,QDM),(CRESSMAN,RASTER),
       (CRESSMAN,QDM),(BARNES,EXTREME),(CRESSMAN,EXTREME),(BARNES,DYNAMIC),(ORDINARY,SCALING),(ORDINARY,EXTREME)}
PM={"particulate_matter_2p5","mass_concentration_of_pm2p5_ambient_aerosol_in_air","pm25"}


def source_index(rows,p):
    if len(p["parents"])==1:
        root=rows[p["parents"][0]]
        if root["operation"]=="source":
            name=root["parameters"]["source"]
            if name.startswith("source") and name[6:].isdigit():
                return int(name[6:])


def route(rows,b):
    if len(rows)!=3 or len(b["parents"])!=1:
        return None
    key,=b["parents"]
    a=rows[key]
    pair=(a["operation"],b["operation"])
    root=source_index(rows,a)
    if pair not in PAIRS or root is None or a["parameters"]:
        return None
    return key,root,pair


def _field(dataset,name,*,long_tail=False):
    f=dataset.get(name)
    if (f is None or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
            or not 2<=f.sizes["time"]<=(1460 if long_tail else 512) or f.size>262144
            or f.time.dtype.kind!="M" or np.isnat(f.time.values).any()
            or not np.all(np.diff(f.time.values)==np.timedelta64(1,"D"))
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or not _utc_declared(dataset,f) or not _identity(dataset) or dataset.attrs.get("crs")!="EPSG:4326"
            or _protected(dataset.attrs,f.attrs,f.time.attrs)
            or "time_bounds" in dataset or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or any(f.attrs.get(k) or dataset.attrs.get(k) for k in
                ("fusion_method","calibration_signature","bias_adjustment_applied","recovery_mask"))):
        raise SchemaError("Daily station interpolation needs original complete same-phase daily UTC instants, no intervals, estimates as truth or held data")
    from .projected_timed_area_mean import _check_model_time_roles

    _check_model_time_roles(dataset, f)
    return f


def _axes(grid):
    if (not isinstance(grid,xr.Dataset) or grid.data_vars or set(grid.coords)!={"lat","lon"}
            or grid.attrs.get("crs")!="EPSG:4326" or not _identity(grid)
            or _protected(grid.attrs,grid.lat.attrs,grid.lon.attrs)
            or any(grid[a].dims!=(a,) or not 2<=grid[a].size<=16 or grid[a].dtype.kind not in "fiu"
                   or not np.isfinite(grid[a]).all() or not np.all(np.diff(grid[a])>0) for a in ("lat","lon"))):
        raise SchemaError("Daily station interpolation needs a small independent geometry-only WGS84 centre lattice")
    return grid


def _quantity(f,kind):
    unit=f.attrs.get("units")
    quantity=f.attrs.get("physical_variable")
    return (quantity=="air_temperature" and unit=="K") if kind=="temperature" else (
             quantity in PM and unit in {"ug/m3","ug m-3","µg/m³"})


def prepare(context,kind,*,long_tail=False):
    raw,=context.sources
    ds=raw.dataset;f=_field(ds,context.variable,long_tail=long_tail)
    g=_axes(context.parameters.get("target_grid"))
    if (raw.history or context.validation_reference is not None or context.auxiliaries
            or context.model_constraints.get("require_uncertainty") or context.parameters.get("require_uncertainty")
            or not _quantity(f,kind) or _identity(g)==_identity(ds)
            or context.parameters.get("observation_crs")!="EPSG:4326"
            or any(not np.array_equal(g[a],context.target_lat if a=="lat" else context.target_lon) for a in ("lat","lon"))
            or any(f[a].size<2 or f[a].dtype.kind not in "fiu" or not np.isfinite(f[a]).all()
                   or not (np.diff(f[a])>0).all()
                   or g[a].min()<f[a].min() or g[a].max()>f[a].max() for a in ("lat","lon"))):
        raise SchemaError("Daily station interpolation requires independent actual measured data and the checked target quantity/centres")
    if long_tail:
        from .station_batch_metpy import checked_network

        rows=checked_network(context.observations,ds,f)
    else:
        rows=_role_rows(context.observations,ds,f,max_rows=16_384)
    if _identity(g)==_identity(context.observations):
        raise SchemaError("A station network cannot be submitted as both measurements and target geometry")
    if kind=="particulate" and any((q.value<0).any() for q in rows):
        raise SchemaError("Verified nonnegative particulate observations cannot be negative or signed departures")
    return f,g,rows


def run(context,plugin,spec):
    # Existing station kernel invoked separately, checking coverage, row count
    # and each UTC epoch before forming one genuine time cube.
    from .station_batch_metpy import FixedNetwork, run_actual

    result=(run_actual(context,plugin,spec) if isinstance(spec[-1],FixedNetwork)
            else compute(context,plugin,spec,daily_metpy=True))
    ds=result.data.dataset
    ds.attrs.update(station_interpolation_origin=plugin.spec.id)
    return result


def statistics_receipt(context,parent):
    proof=(parent.get("report") or {}).get(RECEIPT)
    op=parent.get("algorithm")
    if op not in {BARNES,CRESSMAN} or not isinstance(proof,dict):
        return None
    f=context.sources[0].dataset[context.variable]
    if (proof.get("times")!=f.time.size or proof.get("operator")!=op
            or not np.all(np.diff(f.time.values)==np.timedelta64(1,"D"))
            or not _quantity(f,"temperature")):
        raise SchemaError("Xclim needs actual MetPy daily state support with fixed UTC phase")
    return dict(utc_phase=str(pd.Timestamp(f.time.values[0]).time()),new_state_instants=f.time.size,
                source_state_instants=f.time.size,no_full_day_mean_claim=True,
                independent_measured_barnes_native=op==BARNES,
                independent_measured_cressman_native=op==CRESSMAN)


def checked_single_particulate(context):
    from .metpy_measured_residual import _checked

    raw=context.sources[0].dataset
    f=raw[context.variable]
    rows=_checked(context.observations)
    if (not _quantity(f,"particulate") or (rows.value<0).any()
            or context.model_constraints.get("nonnegative") is False
            or _identity(rows)==_identity(raw) or not _identity(raw)
            or context.validation_reference is not None or context.auxiliaries):
        raise SchemaError("Nonnegative station scope requires original independent nonnegative physical PM2.5 concentrations, not signed departures")


def check_nonnegative(context,parent,*,series):
    f=context.sources[0].dataset[context.variable]
    report=parent.get("report") or {}
    op=parent.get("algorithm")
    proof=report.get(RECEIPT)
    from .gp_observation_interpolation_parent import RECEIPT as INTERPOLATION
    if context.model_constraints.get("nonnegative") is False or not _quantity(f,"particulate"):
        raise SchemaError("Nonnegative station scope is for physical PM2.5, not signed departures")
    if ((op!=BARNES or not isinstance(proof,dict) or proof.get("times")!=f.sizes.get("time"))
        if series else (op!=CRESSMAN or not report.get(INTERPOLATION)
                        or report.get("verified_observation_epoch")!=str(f.time.values))):
        raise SchemaError("Nonnegative station scope requires independent actual matched UTC station-fit evidence")
    ds=context.sources[0].dataset
    if (not _utc_declared(ds,f) or not np.isfinite(f).all() or (f<0.).any()
            or f.dims!=(("time","lat","lon") if series else ("lat","lon"))
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or any(not np.array_equal(f[a],context.target_lat if a=="lat" else context.target_lon) for a in ("lat","lon"))
            or context.parameters.get("raster_target_times") is not None
            or context.parameters.get("target_time") is not None):
        raise SchemaError("Nonnegative station check must retain actual complete nonnegative centres and UTC; cannot resample")
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
               reason_code="VERIFIED_METPY_PM25_ALREADY_NONNEGATIVE",retained_values=f.size,
               reason="站测插值的实际 PM2.5 中心值已全部非负；保留 A 产物，不重复裁剪。")


def prior_recipe(rows,b):
    hit=route(rows,b)
    if hit is None or hit[2][1] not in FIT_METHODS:
        return None
    if b["parameters"].get("replay_training_prefix") is False:
        raise ValueError("Daily station calibration must run the same actual earlier network")
    return hit[1],*hit[2]


def bind_prior(context,executor,receipt):
    from .prior_graph_replay import validate_replay_binding, _same_support

    index,producer,consumer=receipt
    long=consumer==EXTREME
    p=context.parameters
    priors=p.get("prior_resources")
    variable=context.variable
    raw=executor.context.sources[index].dataset
    now=_field(raw,variable,long_tail=long)
    live=context.sources[0]
    if (not isinstance(priors,dict) or not all(k in priors for k in
            ("training_reference","historical_simulation",EARLIER)) or p.get("fitted_state") is not None
            or p.get("adjustment_kind","+")!="+" or p.get("observation_state_update")):
        raise ValueError("Daily station calibration needs separate earlier measured network, original earlier calendar and independent measured centre reference")
    if not live.history or live.history[-1].method!=producer or not live.history[-1].parameters.get(RECEIPT):
        raise ValueError("Daily station calibration requires an actual current station network fit, not an archived raster")
    historical,reference,network=(priors[k] for k in ("historical_simulation","training_reference",EARLIER))
    cutoff=min(pd.Timestamp(now.time.values[0]),pd.Timestamp(p.get("prior_replay_application_start",now.time.values[0])))
    for role,ds in (("historical_simulation",historical),("training_reference",reference)):
        validate_replay_binding(role,ds,raw,variable,cutoff)
    earlier=_field(historical,variable,long_tail=long)
    independent=_field(reference,variable,long_tail=long)
    app=live.dataset[variable]
    first=_identity(executor.context.observations)
    previous=_identity(network)
    if (not first or not previous or first==previous or _identity(reference) in {first,previous}
            or not earlier.time.equals(independent.time) or not now.time.equals(app.time)
            or pd.Timestamp(now.time.values[0]).time()!=pd.Timestamp(earlier.time.values[0]).time()
            or len(earlier.time)<(365 if long else max(20,2*int(p.get("nquantiles",20))))
            or (long and (app.time.size<365 or app.lat.size*app.lon.size>16))
            or independent.attrs.get("spatial_semantics")!="point" or not _quantity(independent,"temperature")
            or not np.isfinite(independent).all()):
        raise ValueError("Earlier station replay and independent fixed sensor centres must have distinct identities, matched exact UTC, phase, units and full training support")
    # A fitted earlier estimate is not accepted as input: rerun the actual
    # observed stations against the same checked centre geometry.
    clean_ctx=replace(executor.context,sources=(EcoDataBundle(historical),),observations=network,
         auxiliaries=(),validation_reference=None,validation_role=None,
         parameters={k:executor.context.parameters[k] for k in ("target_grid","observation_crs")})
    historical_scope=prepare(clean_ctx,"temperature",long_tail=long)
    current_p=prepare(executor.context,"temperature",long_tail=long)
    def sites(rows):
        from .station_batch_metpy import FixedNetwork

        first=rows.first if isinstance(rows,FixedNetwork) else rows[0]
        return first.sort_values("station_id")[["station_id","latitude","longitude"]].reset_index(drop=True)
    if not sites(historical_scope[2]).equals(sites(current_p[2])):
        raise ValueError("Daily calibration requires the same measured station IDs and true locations in current and earlier periods")
    A=run(clean_ctx,executor.registry.get(producer),historical_scope)
    old=A.data.dataset
    _same_support(old,live.dataset,variable)
    _same_support(old,reference,variable,confirmed_station_point_pair=True)
    if np.any(np.ptp(old[variable].values,axis=0)<.01) or np.any(np.ptp(independent.values,axis=0)<.01):
        raise ValueError("Earlier station replay requires varied paired observations at every target centre")
    if long:
        from .native_median_extreme import check_tail

        check_tail(p,independent,old[variable],app)
    info=dict(status="REFITTED_ON_REPLAYED_HISTORY",operations=[producer],historical_source_id=historical.attrs["source_id"],
              observed_source_id=reference.attrs["source_id"],verified_same_original_measured_sites=True,
              verified_independent_exact_target_measurements=True,training_records=earlier.sizes["time"],
              actual_earlier_days=earlier.sizes["time"],application_values_used_for_fitting=False,
              application_unlabelled_distribution_used_for_adjustment=consumer in {QDM,EXTREME},used_acceptance_labels_for_fitting=False)
    info["consumer"]=consumer
    if consumer==DYNAMIC:
        from .station_batch_metpy import frozen_dynamic

        return frozen_dynamic(context,reference,old,info)
    return replace(context,parameters={**p,PRIOR:TOKEN, "historical_simulation":old[variable].assign_attrs(split="train"),
             "training_reference":independent.assign_attrs(split="train"),"calibration_source_id":raw.attrs["source_id"],
             "resource_preparation":dict(p.get("resource_preparation",{}),prior_graph_replay=info)})


TOKEN=object()
