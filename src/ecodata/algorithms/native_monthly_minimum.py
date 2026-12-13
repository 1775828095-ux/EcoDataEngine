"""Recovery of C12 actual earlier per-position precipitation ratios before native sample minimum."""
from dataclasses import replace
import numpy as np
import pandas as pd
from .native_nearest_edk import _identity,_protected

A="bias.prior_series_monthly_ratio"
B="spatial.xarray_min"
KEY="_executor_original_monthly_minimum"
TOKEN_KEY="_verified_native_original_monthly_minimum_prior"
TOKEN=object()


def public(graph):
    if len(graph["nodes"])!=2:return None
    a,b=graph["nodes"]
    if (a["algorithm"]==A and b["algorithm"]==B and len(a["parents"])==1
            and b["parents"]==[a["id"]] and graph["output"]==b["id"] and not b["parameters"]
            and set(a["parameters"])<={"replay_training_prefix"} and a["parameters"].get("replay_training_prefix") is not False):
        return a,b


def compiled(records):
    if len(records)==3:
        for key,b in records.items():
            if b["operation"]!=B or b["parameters"] or len(b["parents"])!=1:continue
            a=records[b["parents"][0]]
            if (a["operation"]==A and len(a["parents"])==1 and set(a["parameters"])<={"replay_training_prefix"}
                    and a["parameters"].get("replay_training_prefix") is not False
                    and records[a["parents"][0]]["operation"]=="source"):
                return b["parents"][0]


def _check(ds,variable,*,measured=False):
    from .prior_graph_replay import _bounds
    from .raster_reconstruction_task import _utc_declared
    from .projected_timed_area_mean import _check_model_time_roles

    f=ds.get(variable)
    if (f is None or f.dims!=("time","lat","lon") or f.size>262144 or min(f.lat.size,f.lon.size)<4
            or not _identity(ds) or ds.attrs.get("crs")!="EPSG:4326"
            or _protected(ds.attrs,f.attrs,f.time.attrs) or not _utc_declared(ds,f)
            or f.attrs.get("spatial_semantics")!=("point" if measured else "grid_estimate")
            or f.attrs.get("physical_variable")!="precipitation_amount"
            or f.attrs.get("units")!="mm/day" or f.attrs.get("temporal_semantics")!="accumulation"
            or f.attrs.get("data_kind")!="continuous" or not f.attrs.get("physical_definition")
            or not np.isfinite(f).all() or (f<0.).any()
            or any(x.attrs.get(k) for x in (ds,f) for k in
                   ("calibration_signature","bias_adjustment_applied","fusion_method","distribution_transform","recovery_mask"))):
        raise ValueError("Monthly sample minimum requires original nonnegative daily modeled centres and independent surveyed rain gauges, not areas or preadjusted values")
    if not measured:_check_model_time_roles(ds, f)
    bounds=_bounds(ds,variable)
    if (bounds is None or not np.array_equal(f.time,bounds[:,0])
            or not np.array_equal(bounds[:,0],bounds[:,0].astype("datetime64[D]"))
            or not np.all(bounds[:,1]-bounds[:,0]==np.timedelta64(1,"D"))
            or not np.array_equal(bounds[1:,0],bounds[:-1,1])):
        raise ValueError("Monthly sample minimum needs actual contiguous UTC daily collection windows")
    if measured:
        sites=ds.get("station_id")
        if (sites is None or sites.dims!=("lat","lon")
                or len(identities:=set(np.char.lower(np.char.strip(sites.values.astype(str))).ravel()))!=f.lat.size*f.lon.size
                or any(x.lower() in {"","unknown","nan","none"} for x in identities)
                or (ds.get("qc_flag") is not None and not np.all(ds.qc_flag.values=="VALID"))):
            raise ValueError("Each native measured centre needs one independent valid defensibly identified gauge")
    return f,bounds


def prepare(context,original):
    from .prior_graph_replay import _same_support,validate_replay_binding
    from . import spatial_quantile_prior
    p=context.parameters
    ds=original.dataset;v=context.variable
    supplied=p.get("prior_resources") or {}
    if (original.history or context.validation_reference is not None or context.observations is not None
            or context.auxiliaries or p.get("observation_state_update") or p.get("fitted_state") is not None
            or set(supplied)!={"training_reference","historical_simulation"}):
        raise ValueError("Native monthly-to-minimum fit needs two separate untouched earlier files, not prediction or evaluation labels")
    f,clock=_check(ds,v)
    h=supplied["historical_simulation"];r=supplied["training_reference"]
    o,hclock=_check(h,v);measured,rclock=_check(r,v,measured=True)
    cutoff=min(pd.Timestamp(clock[0,0]),pd.Timestamp(p.get("prior_replay_application_start",clock[0,0])))
    for role,prior in (("historical_simulation",h),("training_reference",r)):
        validate_replay_binding(role,prior,ds,v,cutoff)
    _same_support(ds,h,v)
    _same_support(ds,r,v,confirmed_station_point_pair=True)
    if (not np.array_equal(hclock,rclock) or not pd.Timestamp(hclock[0,0]).is_month_start
            or not pd.Timestamp(hclock[-1,1]).is_month_start or len(hclock)<365
            or set(pd.DatetimeIndex(o.time.values).month)!=set(range(1,13))):
        raise ValueError("Monthly-to-minimum prior needs complete, earlier aligned gauges and original model windows over all 12 months")
    g=p.get("target_grid")
    targets=spatial_quantile_prior._exact_axes(g,ds,h,r,g,B)
    if any(not np.array_equal(targets[a][1],context.target_lat if a=="lat" else context.target_lon) for a in ("lat","lon")):
        raise ValueError("Monthly-to-minimum needs its actual disjoint native sample geometry")
    native=o.groupby("time.month").sum("time")
    real=measured.groupby("time.month").sum("time")
    factor=real/native
    if not np.isfinite(factor).all() or (native<=0).any() or (real<0).any():
        raise ValueError("Monthly-to-minimum cannot fit unsupported dry/model-free months or unrelated centres")
    state=factor.to_dataset(name="monthly_ratio").assign_attrs(calibration_source_id=ds.attrs["source_id"],
             training_end=str(o.time.values[-1]),unit=f.attrs["units"],replay_grid_support="exact_post_transform")
    receipt=dict(status="FROZEN_EARLIER_NATIVE_RAIN_RATIO",source_gauges=measured.lat.size*measured.lon.size,
                 source_id=h.attrs["source_id"],independent_measured_source_id=r.attrs["source_id"],
                 matched_earlier_days=len(hclock),used_acceptance_labels_for_fitting=False,
                 application_values_used_for_fitting=False,all_twelve_native_months=True,
                 actual_area_statistic=False)
    return replace(context,parameters={**p,"fitted_state":state,TOKEN_KEY:TOKEN,
                 "resource_preparation":{**p.get("resource_preparation",{}),"native_monthly_minimum_prior":receipt}})


def finish(context,result,parent):
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
    from .spatial_quantile_prior import _reduced_values

    live=context.sources[0]
    a=live.dataset;v=context.variable
    proof=parent.get("task_resources",{}).get("native_monthly_minimum_prior")
    if not proof:return result
    if (parent.get("algorithm")!=A or not live.history or live.history[-1].method!=A
            or a.attrs.get("calibration_signature")!="prior_series_monthly_ratio"):
        raise ValueError("Monthly sample minimum requires the live separately fitted preceding monthly model")
    d=result.data.dataset;f=d[v]
    axes={axis:(a[axis].values,d[axis].values) for axis in ("lat","lon")}
    if not np.array_equal(_reduced_values(a[v].values,axes,B),f) or not np.array_equal(f.time,a.time):
        raise ValueError("Minimum must compute each actual preceding monthly-corrected four-centre sample, with no temporal mixing")
    if "time_bounds" not in d:d["time_bounds"]=a.time_bounds
    if not np.array_equal(d.time_bounds,a.time_bounds):
        raise ValueError("Minimum cannot modify actual original UTC intervals")
    d.time.attrs={**a.time.attrs,"bounds":"time_bounds"}
    attrs=dict(spatial_semantics="grid_estimate",spatial_statistic="sample_min",
               areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               spatial_support_basis="minimum of four actual earlier-calibrated model centres; not observed area",
               source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    d.attrs.update(attrs);f.attrs.update(attrs)
    return replace(result,report={**result.report,"consumed_actual_scoped_monthly_prior":True,
                  "sampled_centres_per_output":4,"destination_area_statistic_verified":False})
