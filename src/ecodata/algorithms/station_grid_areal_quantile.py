"""Exactly scoped, split-aware native area quantiles followed by a different point task."""
import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .station_grid_native_cubic import reject_protected_clock
from .station_grid_fusion import (_daily,canonical_daily_bounds,declared_utc_day,station_identity)
from .legacy_daily_conservative_station import _bounds

EQM="bias.xsdba_eqm"
QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"
SCALING="bias.xsdba_scaling"
PAIRS={EQM:"fusion.station_grid_ratio",QDM:"fusion.station_grid_affine",
       DQM:"fusion.station_grid_ratio",SCALING:"fusion.station_grid_ratio"}
DYNAMIC="bias.dynamic_regime"
DYNAMIC_OBSERVATIONS="_checked_independent_areal_dynamic_observations"
PAIRS[DYNAMIC]="fusion.station_grid_affine"
MONTHLY="fusion.station_grid_monthly_ratio"
ROUTES=frozenset(PAIRS.items())|{(QDM,MONTHLY),(EQM,MONTHLY)}

def accepts(operation,consumer):
    return (operation,consumer) in ROUTES
MODEL="station_area_calibration_model"
MEASURED="station_area_calibration_reference"
RECEIPT="triple_window_areal_quantile_then_independent_point"
STORAGE="original_oldest_area_quantile_pair"
COMPILED="_station_areal_quantile_prefix"
_ROLES={"simulation","historical_simulation","model","forecast"}
_META=("units","physical_variable","physical_definition","temporal_semantics","spatial_semantics")
_LIMIT=250_000


def _empty(algorithm,parameters):
    if algorithm==SCALING:
        return set(parameters)<={"adjustment_kind"} and parameters.get("adjustment_kind","+")=="+"
    if algorithm in PAIRS:
        count=parameters.get("nquantiles",20)
        return (set(parameters)<={"nquantiles","adjustment_kind"} and type(count) is int and 4<=count<=40
                and parameters.get("adjustment_kind","+")=="+")
    return not parameters or parameters=={"sampling":"nearest"}


def checked_pair(operation,consumer,a,b):
    if operation==DYNAMIC:
        return set(a)<={'min_relative_gain','min_block_win_fraction'} and b=={'sampling':'bilinear'}
    return _empty(operation,a) and _empty(consumer,b)


def frozen_earlier_dynamic(model,ref,v,gauge):
    from .primary_dynamic_prior import _Prior,_KEY
    m,r=model[v],ref[v]
    ny,nx=m.sizes['lat'],m.sizes['lon']
    if (not 6<=ny<=16 or not 6<=nx<=16 or not 60<=m.time.size<=730
        or bool((m<=0).any()) or bool((r<=0).any())
        or any(not float(m[k][0])<float(gauge[k].item())<float(m[k][-1])
               or np.any(np.isclose(float(gauge[k].item()),m[k].values,rtol=0,atol=1.e-9)) for k in ('lat','lon'))):
        raise ValueError('Areal dynamic needs original earlier wet model/area means and an interior, multi-cell point covariate')
    src,observed=m.mean('time'),r.mean('time')
    xx,yy=np.meshgrid(m.lon.values,m.lat.values)
    row,col=np.indices((ny,nx)); blocks=row//2*((nx+1)//2)+col//2
    receipt=dict(independent_native_areal_dynamic=True,earlier_actual_days=len(m.time),
        measured_native_areas=ny*nx,distinct_spatial_blocks=len(np.unique(blocks)),
        separate_earlier_measured_area_id=ref.attrs['source_id'],
        used_acceptance_labels_for_fitting=False,used_application_values_for_fitting=False,
        multiple_model_cells_required_for_point_transfer=True)
    frame=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),value=observed.values.ravel(),
        split='train',qc_flag='VALID',unit='mm/day'))
    frame.attrs.update(source_id=ref.attrs['source_id'],source_role='measured',spatial_semantics='cell_mean')
    return {_KEY:_Prior(src,blocks.ravel(),receipt),DYNAMIC_OBSERVATIONS:frame},receipt


def actual_earlier_application(context,fit,operation):
    from dataclasses import replace
    return replace(context,observations=fit[DYNAMIC_OBSERVATIONS]) if operation==DYNAMIC else context


def public(graph):
    """Two actual nodes only; no converter, sourced at separate originals."""
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if (not accepts(a["algorithm"],b["algorithm"]) or b["id"]!=graph["output"] or
            len(a["parents"])!=1 or len(b["parents"])!=2 or b["parents"][0]!=a["id"] or
            not checked_pair(a["algorithm"],b["algorithm"],a["parameters"],b["parameters"])):
        return None
    model,gauge=a["parents"][0],b["parents"][1]
    return (model,gauge) if model!=gauge and all(x.startswith("source:") for x in (model,gauge)) else None


def compile_exact(records,sink):
    actual=records[sink]
    if actual["operation"] not in {b for _,b in ROUTES} or len(actual["parents"])!=2:
        return None
    a,gauge=actual["parents"]
    step=records[a]
    if (not accepts(step["operation"],actual["operation"]) or len(step["parents"])!=1 or
            not checked_pair(step["operation"],actual["operation"],step["parameters"],actual["parameters"])):
        return None
    model=step["parents"][0]
    def idx(key):
        row=records[key]
        name=row["parameters"].get("source")
        return int(name[6:]) if row["operation"]=="source" and isinstance(name,str) and name.startswith("source") and name[6:].isdigit() else None
    i,j=idx(model),idx(gauge)
    return (a,i,j,step["operation"],actual["operation"]) if i is not None and j is not None and i!=j else None


def reject_role(ds,variable):
    """Never read field values when a data, axial, CF alias, or member role forbids fit."""
    reject_protected_clock(ds,method="Areal quantile")
    for attrs in (ds.attrs,*[z.attrs for z in ds.variables.values()]):
        if (_protected(attrs) or str(attrs.get("protected","")).strip().casefold() in {"1","true"}
                or any(str(attrs.get(k,"")).strip().casefold() in _PROTECTED|{"reference","truth","validation_reference"}
                       for k in ("role","partition","data_role","validation_role","ecodata_resource_role","phase","sample_phase"))):
            raise ValueError("Areal quantile requires earlier original unprotected values, not retained evaluation data")
    if any(n in ds for n in _ROLE_LABELS):
        raise ValueError("Areal quantile requires individually declared pure earlier files, not mixed role rows")
    if ds.get(variable) is None or ds[variable].size>_LIMIT:
        raise ValueError("Original native areal quantile field exceeds the bounded replay budget or is missing")


def _prepared(d,v,role,source_id):
    reject_role(d,v)
    f=d[v]
    actual=d.attrs.get("source_role")
    permitted={"measured","observations","observation","station_observations"} if role==MEASURED else _ROLES
    for attrs in (d.attrs,f.attrs):
        if (attrs.get("source_role",actual) not in permitted or
                (attrs.get("ecodata_resource_provenance") is not None and attrs["ecodata_resource_provenance"] not in permitted) or
                any(attrs.get(k) for k in ("algorithm_id","distribution_transform","bias_adjustment_applied",
                       "recovery_mask","fusion_method","calibration_signature","spatial_statistic"))):
            raise ValueError("Areal quantile requires true untreated native model and distinct earlier measured cell areas")
    if role and (d.attrs.get("ecodata_resource_role")!=role or d.attrs.get("ecodata_resource_for")!=source_id
                 or d.attrs.get("ecodata_resource_variable")!=v or d.attrs.get("split")!="train"):
        raise ValueError("Areal quantile resources must declare this exact source, variable and training role")
    expected=("mm/day","precipitation_amount")
    if (d.attrs.get("crs")!="EPSG:4326" or f.dims!=("time","lat","lon") or
            any(d.sizes[a]<2 for a in ("lat","lon"))
            or tuple(f.attrs.get(k) for k in _META[:2])!=expected or not f.attrs.get(_META[2])
            or tuple(f.attrs.get(k) for k in _META[3:])!=("accumulation","cell_mean")):
        raise ValueError("Areal quantile fitting requires original WGS84 daily rainfall cell means, never point or centre estimates")
    for k in ("lat","lon"):
        _bounds(d,k)
    d=canonical_daily_bounds(d)
    _daily(d,v); declared_utc_day(d,v)
    day=d.time_bounds.values[:,0]
    if not np.array_equal(day,day.astype("datetime64[D]")):
        raise ValueError("Areal quantile requires exact complete UTC daily intervals")
    if not bool(np.isfinite(f).all()) or bool((f<0).any()):
        raise ValueError("Areal quantile needs complete finite nonnegative model and measurements over actual native cells")
    return d


def _whole_year(ds):
    days=ds.time_bounds.values
    start,stop=map(pd.Timestamp,(days[0,0],days[-1,1]))
    return start.month==start.day==1 and stop==start+pd.DateOffset(years=1) and len(days) in (365,366)


def inputs(full,index,gauge_index,operation,consumer=None):
    """Keep the oldest independent native area pair, earlier B gauge, and live window apart."""
    scope=full.parameters["_station_grid_workflow"]
    v=full.variable
    origin,gauge=(full.sources[i].dataset for i in (index,gauge_index))
    linked=scope.get(STORAGE)
    for i in (index,gauge_index):
        if issue:=scope.get("issues",{}).get(i):
            raise ValueError(issue)
    old=scope.get("historical",{}).get(index)
    prior_gauge=scope.get("station",{}).get(gauge_index)
    if not linked or not old or not prior_gauge:
        raise ValueError("No scientifically verified areal quantile same-prefix replay: needs the two oldest original area members and separate earlier station/grid files")
    m,r=(linked[k] for k in (MODEL,MEASURED))
    older=old["dataset"]
    g_old=prior_gauge["dataset"]
    ids=(_identity(origin),_identity(r["dataset"]),_identity(gauge))
    if (not all(ids) or len(set(ids))!=3 or _identity(m["dataset"])!=ids[0] or
            _identity(older)!=ids[0] or _identity(g_old)!=ids[2]):
        raise ValueError("Areal measurement, weather model and point gauge must have distinct physical source identities")
    members=[item.get("member") for item in (m,r,old,prior_gauge)]
    if (any(x is None for x in members) or len(set(members))!=4 or
            len({id(item["dataset"]) for item in (m,r,old,prior_gauge)})!=4):
        raise ValueError("Areal and point fits require separate recorded original members; no aliasing")
    source_id=origin.attrs.get("source_id")
    # Roles and budgets for every member are checked before loading any numerics.
    for ds in (origin,older,m["dataset"],r["dataset"],g_old,gauge):
        reject_role(ds,v)
    origin=_prepared(origin,v,None,source_id)
    older=_prepared(older,v,None,source_id)
    model=_prepared(m["dataset"],v,MODEL,source_id)
    ref=_prepared(r["dataset"],v,MEASURED,source_id)
    f=origin[v]
    for ds in (older,model,ref):
        if (tuple(ds[v].attrs.get(k) for k in _META)!=tuple(f.attrs.get(k) for k in _META)
                or any(not np.array_equal(ds[k],origin[k]) or
                       not np.array_equal(_bounds(ds,k)[1],_bounds(origin,k)[1]) for k in ("lat","lon"))):
            raise ValueError("Areal quantile windows and independent areal measurements must describe the same original cell bounds")
    if (not np.array_equal(model.time_bounds,ref.time_bounds) or not np.array_equal(model.time,ref.time)
            or model.time_bounds.values[-1,1]>=older.time_bounds.values[0,0]
            or older.time_bounds.values[-1,1]>=origin.time_bounds.values[0,0]):
        raise ValueError("Areal quantile needs aligned oldest original areas, strictly before separate station training then application")
    if station_identity(gauge)!=station_identity(g_old):
        raise ValueError("Separate earlier and current gauge must describe the same original instrument location")
    for model_grid,point in ((origin,gauge),(older,g_old)):
        point=canonical_daily_bounds(point)
        _daily(point,v); declared_utc_day(point,v)
        if (not np.array_equal(model_grid.time,point.time)
                or not np.array_equal(model_grid.time_bounds,point.time_bounds)):
            raise ValueError("Areal model and its independent gauge need the same exact UTC reporting intervals in each B window")
    if operation in {DQM,QDM} and (not all(_whole_year(a) for a in (older,origin)) or len(older.time)!=len(origin.time)):
        # Official QDM computes ranks from each unlabeled model application
        # block. Use predeclared, comparable complete year cohorts, not a
        # short preview against a full year, or held measurements for ranks.
        raise ValueError(f"Areal {operation.rsplit('_',1)[-1].upper()} station replay needs its same-sized complete earlier and application UTC-year model cohorts")
    if consumer==MONTHLY:
        if not (_whole_year(older) and _whole_year(origin)):
            raise ValueError("Independent monthly point fitting needs every complete true UTC month from an earlier year and the actual application year")
        if not np.isfinite(g_old[v]).all() or bool((g_old[v]<0).any()):
            raise ValueError("Independent monthly point fitting needs all actual earlier measured daily values; never use filled or held gauge data")
        windows=canonical_daily_bounds(g_old).time_bounds.values
        dates=pd.DatetimeIndex(windows[:,0])
        if not np.array_equal(windows,older.time_bounds.values) or len(np.unique(dates.month))!=12:
            raise ValueError("Independent monthly point fitting needs matching measured daily pairs in every prior calendar month")
    for site in (gauge,g_old):
        for axis in ("lat","lon"):
            z=float(site[axis].item())
            _,bounds=_bounds(origin,axis)
            inside=np.flatnonzero((z>bounds[:,0]+1.e-9)&(z<bounds[:,1]-1.e-9))
            distance=abs(origin[axis].values-z)
            nearest=np.flatnonzero(np.isclose(distance,distance.min(),atol=1.e-9,rtol=0))
            if len(inside)!=1 or not np.array_equal(inside,nearest):
                raise ValueError("Actual station must lie unambiguously inside its original native model cell")
    fit={k:ds[v].assign_attrs(**{**ds[v].attrs,"split":"train","source_id":ds.attrs["source_id"],
                                "source_role":ds.attrs["source_role"]})
         for k,ds in (("historical_simulation",model),("training_reference",ref))}
    resource,marked=frozen_earlier_dynamic(model,ref,v,gauge) if operation==DYNAMIC else ({},{})
    return {**fit,**resource,"calibration_source_id":source_id},dict(
        **marked,
        oldest_area_days=len(model.time),earlier_native_model_days=len(older.time),actual_model_application_days=len(origin.time),
        oldest_area_field_ids=[m.get("field_id"),r.get("field_id")],cross_support_station_missing_only=True,
        independent_earlier_measured_area_id=ref.attrs["source_id"],independent_earlier_point_id=gauge.attrs["source_id"],
        held_station_values_used=False,computed_qdm_ranks_from_each_entire_unlabeled_model_block=operation==QDM,
        computed_dqm_trend_from_each_entire_unlabeled_model_block=operation==DQM,
        independently_fitted_additive_area_scaling=operation==SCALING,
        distinct_point_consumer=consumer,whole_earlier_months_required=consumer==MONTHLY)


def output(original,actual,v,operation):
    """Keep true support and physical model provenance, not xsdba's ref attrs."""
    src,out=original[v],actual[v]
    if (actual.attrs.get("bias_adjustment_applied")!=operation or _identity(actual)!=_identity(original)
            or out.dims!=src.dims or out.attrs.get("units")!="mm/day"
            or out.attrs.get("spatial_semantics") not in (None,"cell_mean")
            or any(not np.array_equal(actual[k],original[k]) for k in ("lat","lon","time","time_bounds"))
            or any(not np.array_equal(_bounds(actual,k)[1],_bounds(original,k)[1]) for k in ("lat","lon"))
            or not bool(np.isfinite(out).all()) or bool((out<0).any())):
        raise ValueError("Actual area quantile violated finite nonnegative native area support or its own exact source/time")
    f=out.assign_attrs(**{**src.attrs,"source_role":"model_estimate",
        "ecodata_resource_provenance":"model_estimate"})
    return actual.assign({v:f}).assign_attrs(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
