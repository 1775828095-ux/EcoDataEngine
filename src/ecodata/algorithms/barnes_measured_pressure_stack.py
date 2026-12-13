"""Run Barnes independently on original same-UTC measured isobaric cohorts."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.io.structures import table_dataset,table_frame
from .contracts import AlgorithmResult
from .native_nearest_edk import _PROTECTED,_ROLE_LABELS,_identity,_protected
from .pressure_plane import _pressure_axes,_verified_values,_SCALES,_utc_snapshot
from .workflow_station_ports import checked_observation_parent

A="station.metpy_barnes"
B="vertical.metpy"
KEY="_executor_original_barnes_measured_pressure_stack"
RESOURCE="barnes_original_pressure_profiles"
REGRESSION="station.pykrige_regression"
REGRESSION_RESOURCE="regression_original_independent_measured_isobaric_network"
REGRESSION_KEY="_executor_actual_original_regression_pressure_stack"
UNIVERSAL="station.pykrige_universal"
UNIVERSAL_RESOURCE="universal_original_independent_measured_isobaric_network"
UNIVERSAL_KEY="_executor_actual_original_universal_pressure_stack"
NAMES={A:"Barnes",REGRESSION:"Regression",UNIVERSAL:"Universal"}


def stages(records,ctx,*,producer=A,resource=RESOURCE):
    result=set()
    if ctx.parameters.get(resource) is None:
        return result
    for child in records.values():
        if child["operation"]!=B or len(child["parents"])!=1:
            continue
        k,=child["parents"];r=records[k]
        if (r["operation"]==producer and len(r["parents"])==1 and records[r["parents"][0]]["operation"]=="source"
                and sum(k in z["parents"] for z in records.values())==1):
            result.add(k)
    if not result:
        name=NAMES[producer]
        raise SchemaError(f"Original {name} pressure profiles need the actual {name} to MetPy vertical graph, not detached pressure grids")
    return result


def qualify(ctx,*,producer=A,resource=RESOURCE):
    from .live_station_residual_surface import surface

    bundle=ctx.sources[0];ds=bundle.dataset;v=ctx.variable;f=ds.get(v)
    coords=_pressure_axes(f) if f is not None else []
    name=NAMES[producer]
    p=ctx.parameters.get(resource);native_dem=None
    if producer==REGRESSION:
        from .gp_observation_interpolation_parent import _collateral

        native_dem=_collateral(ctx)
        if (not native_dem or native_dem in {_identity(ds),_identity(p)}
                or str(ctx.auxiliaries[0].attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                or str(ctx.auxiliaries[0].attrs.get("protected","")).strip().casefold() in {"1","true","yes"}):
            raise SchemaError("Pressure Regression needs its separate original static terrain in metres, never as a pressure coordinate")
    if (len(coords)!=1 or bundle.history or ctx.observations is not None or (ctx.auxiliaries and not native_dem) or ctx.validation_reference is not None
            or (producer in {REGRESSION,UNIVERSAL} and isinstance(p,pd.DataFrame) and p.attrs.get("physical_definition")!=f.attrs.get("physical_definition"))
            or not isinstance(p,pd.DataFrame) or not _identity(p) or _identity(p)==_identity(ds)
            or _protected(p.attrs) or p.attrs.get("vertical_sampling")!="measured_isobaric_sample"
            or not {"station_id","pressure","pressure_unit","time","latitude","longitude","value","unit","variable","qc_flag","split"}<=set(p)
            or p.attrs.get("crs")!="EPSG:4326" or p.attrs.get("time_basis")!="UTC"
            or p.attrs.get("temporal_semantics")!="instantaneous"):
        raise SchemaError(f"{name} pressure lifting needs separate original independent measured same-UTC isobaric cohorts, not a surface network")
    coord,=coords
    pressure=_verified_values(coord)
    _utc_snapshot(ds,f)
    if (coord.dims!=(coord.name,) or f.dims!=(coord.name,"lat","lon") or not 3<=coord.size<=12
            or set(f.coords)!={coord.name,"lat","lon","time"} or f.size>100_000 or not np.isfinite(f).all()
            or ctx.model_constraints.get("require_uncertainty") or ctx.parameters.get("require_uncertainty")):
        raise SchemaError(f"{name} profile requires at least three genuine explicitly measured pressure strata with UTC and bounded finite horizontal support")
    frame=ds.isel({coord.name:0},drop=True)
    surface(frame,frame[v],cube=False)
    g=ctx.parameters.get("target_grid")
    if (not isinstance(g,xr.Dataset) or not _identity(g) or _identity(g) in {_identity(p),_identity(ds)}
            or _identity(g)==native_dem or _protected(g.attrs,*(a.attrs for a in g.coords.values()))
            or g.attrs.get("source_role")!="target_geometry" or g.attrs.get("crs")!="EPSG:4326"
            or set(g.coords)!={"lat","lon"} or g.data_vars
            or any(g[a].dims!=(a,) or not 2<=g[a].size<=20 or g[a].dtype.kind not in "fiu"
                   or not np.isfinite(g[a]).all() or not (np.diff(g[a])>0).all()
                   or not f[a].values[0]<g[a].values[0]<=g[a].values[-1]<f[a].values[-1] for a in ("lat","lon"))):
        raise SchemaError(f"{name} profile requires separate approved interior WGS84 centre geometry")
    if str(p.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED or str(g.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED:
        raise SchemaError(f"{name} profile cannot read held partitions")
    if producer in {REGRESSION,UNIVERSAL} and (not p.split.eq("train").all() or not p.qc_flag.eq("VALID").all()
            or str(p.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}):
        raise SchemaError(f"Pressure {name} requires original complete unscored measured samples per stratum")
    for key in (*_ROLE_LABELS,"dataset_split","protected"):
        if key in p and p[key].astype(str).str.strip().str.casefold().isin(
                _PROTECTED if key!="protected" else {"true","yes","1"}).any():
            raise SchemaError(f"{name} profile cannot fit held measurement rows")
    units=set(p.pressure_unit)
    if (len(units)!=1 or not units<=_SCALES.keys() or len(p)>1536 or not pd.api.types.is_numeric_dtype(p.pressure)
            or {"height","z","pressure_proxy","elevation_unit"}&set(p)):
        raise SchemaError(f"{name} profile requires explicit measured Pa/hPa pressure, not a metre or index proxy")
    physical=p.pressure.to_numpy(dtype=float)*_SCALES[next(iter(units))]
    wanted=pressure*_SCALES[coord.attrs["units"]]
    if not np.array_equal(np.unique(physical),np.unique(wanted)):
        raise SchemaError("Each original isobaric measurement cohort must match a genuine native pressure layer exactly")
    if not pd.to_datetime(p.time,utc=True,format="mixed").dt.tz_localize(None).eq(pd.Timestamp(ds.time.values)).all():
        raise SchemaError(f"{name} pressure sites and original layers need the exact actual UTC")
    if set(p.unit)!={f.attrs["units"]} or set(p.variable)!={f.attrs["physical_variable"]}:
        raise SchemaError(f"{name} pressure cohorts need the actual modeled physical identity and unit")
    cohorts=[]
    for h in wanted:
        raw=p.loc[physical==h].copy().drop(columns=["pressure","pressure_unit"])
        raw.time=pd.to_datetime(raw.time,utc=True,format="mixed").dt.tz_localize(None)
        check=checked_observation_parent(table_dataset(raw,crs="EPSG:4326").assign_attrs(p.attrs),field_metadata={})
        t=table_frame(check);t.attrs.update(check.attrs)
        if not 5<=len(t)<=64 or len(t)!=len(raw) or t.station_id.astype(str).str.casefold().duplicated().any():
            raise SchemaError("Every actual pressure layer needs all original unique valid independent development stations")
        cohorts.append(t)
    return coord,g,cohorts


def compute(ctx,plugin,prepared):
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    axis,g,cohorts=prepared
    source=ctx.sources[0].dataset
    v=ctx.variable;producer=plugin.spec.id
    rows=[]
    for i,stations in enumerate(cohorts):
        actual=source.isel({axis.name:i},drop=True)
        local=replace(ctx,sources=(EcoDataBundle(actual),),observations=stations,
                      target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
                      parameters={**ctx.parameters,"observation_crs":"EPSG:4326","target_grid":g})
        r=plugin.run(local)
        f=r.data.dataset[v]
        if (f.dims!=("lat","lon") or any(not np.array_equal(f[k],g[k]) for k in ("lat","lon"))
              or not np.array_equal(f.time,source.time) or not np.isfinite(f).all()
              or r.report["training_count"]!=len(stations) or r.report["dropped_records"]!=0
              or r.report["outside_station_hull_fraction"]!=0 or (producer==REGRESSION and not r.report.get("auxiliary_used"))):
            raise SchemaError("The station kernel must independently fit all approved in-hull sites at each actual pressure and UTC")
        rows.append(f.values.copy())
    support=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
        spatial_support_basis=f"{producer} model estimates at actual pressure-layer reporting centres",
        areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    field={**source[v].attrs,**support}
    out=xr.Dataset({v:((axis.name,"lat","lon"),np.stack(rows),field)},
                   coords={axis.name:axis,"lat":g.lat,"lon":g.lon,"time":source.time},attrs={**source.attrs,**support})
    tag=NAMES[producer].casefold()
    out.attrs[tag+"_original_measured_pressure_cohorts"]=len(cohorts)
    report=dict(backend={A:"MetPy Barnes",REGRESSION:"PyKrige RegressionKriging",UNIVERSAL:"PyKrige UniversalKriging"}[producer],physical_pressures=axis.values.tolist(),pressure_unit=axis.attrs["units"],
         separately_fitted_measured_rows=[len(t) for t in cohorts],actual_verified_UTC=str(source.time.values),
         vertical_estimates_created_in_A=False,measured_station_values_created=False)
    if producer==REGRESSION:
        report.update(static_elevation_covariate_used=True,actual_original_independent_measured_pressure_strata=len(cohorts))
    if producer==UNIVERSAL:
        report.update(actual_original_independent_measured_pressure_strata=len(cohorts),actual_universal_regional_drift=True)
    record=TransformRecord(producer,report,source[v].size,out[v].size)
    return AlgorithmResult(EcoDataBundle(out,(record,)),producer,report)
