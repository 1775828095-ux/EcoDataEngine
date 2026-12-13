"""Two audited original roles for a live timed background→measured residual."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from .live_station_residual_surface import surface
from .native_nearest_edk import _identity, _protected
from .workflow_station_ports import checked_observation_parent

B="fusion.residual"
LINEAR="baseline.temporal_linear"
NONNEGATIVE="constraint.series_nonnegative"
PRODUCERS={LINEAR,NONNEGATIVE}
ORIGINAL="_compiled_hourly_residual_original"
STAGE="_compiled_hourly_residual_stage"
AUDIT="_verified_live_hourly_number_and_residual_role"


def origins(records, row):
    if row["operation"]!=B or len(row["parents"])!=2:
        return None
    a,peer=(records[key] for key in row["parents"])
    if a["operation"] not in PRODUCERS or len(a["parents"])!=1 or peer["operation"]!="source":
        return None
    root=records[a["parents"][0]]
    if root["operation"]!="source":
        return None
    return int(root["parameters"]["source"][6:])


def prep_original(context, method):
    d=context.sources[0].dataset
    f=d.get(context.variable)
    # Leave the existing non-grid paths untouched; B will guard incompatible shapes.
    if f is None or f.dims!=("time","lat","lon") or f.sizes["time"]>24:
        return context
    surface(d,f,cube=True)
    if method!=NONNEGATIVE or context.model_constraints.get("nonnegative") is not None:
        return context
    from ecodata.engines.units import UnitEngine

    if (f.attrs.get("physical_variable")=="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
            and UnitEngine().equivalent(f.attrs["units"],"ug m-3")):
        return replace(context,model_constraints={**context.model_constraints,"nonnegative":True})
    return context


def prepare(context, original, upstream):
    bg,obs=context.sources
    src=bg.dataset; a=original.dataset; raw=obs.dataset
    v=context.variable
    op=upstream.get("algorithm")
    from .workflow_station_ports import residual_uses_scoped_ports

    active=src.get(v)
    if (active is not None and active.dims==("time","lat","lon") and active.sizes["time"]>24
            and residual_uses_scoped_ports(context)):
        # Long already normalized workflows retain their existing behavior.
        return context
    prior=bg.history[-1] if bg.history else None
    o=surface(a,a.get(v),cube=True)
    f=surface(src,src.get(v),cube=True)
    if (original.history or obs.history or prior is None or prior.method!=op or op not in PRODUCERS
            or prior.parameters!=upstream.get("report") or _identity(a)!=_identity(src)
            or not _identity(raw) or _identity(raw)==_identity(a)
            or raw.attrs.get("ecodata_resource_for") not in (None,a.attrs.get("source_id"))
            or _protected(raw.attrs,raw.get("value",{}).attrs if "value" in raw else {})
            or any(key in raw for key in ("z","pressure","pressure_unit","elevation_unit"))
            or any(not np.array_equal(o[q],f[q]) for q in ("time","lat","lon"))
            or any(o.attrs.get(k)!=f.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
            or not np.isfinite(f).all()):
        raise SchemaError("Residual needs live matching original hourly data and distinct unscored same-quantity surface station measurements")
    stations=checked_observation_parent(raw, field_metadata={})
    clock=np.unique(stations.time.values.astype("datetime64[ns]"))
    if (not np.isin(clock,f.time.values).all() or len(clock) not in {1,len(f.time)} or
            any(stations.attrs.get(k)!=val for k,val in (("source_role","measured"),("time_basis","UTC")))):
        raise SchemaError("Measured residual needs either all actual hourly cohorts or one independently measured exact upstream UTC epoch")
    if choices:=context.parameters.get("raster_target_times"):
        if not np.array_equal(np.asarray(choices,dtype="datetime64[ns]"),clock):
            raise SchemaError("Measured residual cannot substitute an unrelated application time")
    if op==LINEAR:
        mask=src.get(f.attrs.get("recovery_mask"))
        changed=np.isnan(o.values)&np.isfinite(f.values)
        if (prior.parameters.get("method")!="linear" or prior.parameters.get("native_hourly_grid") is not True
                or prior.parameters.get("retained_values_unchanged") is not True
                or prior.parameters.get("temporal_extrapolation") is not False
                or mask is None or mask.dims!=f.dims or not np.isin(mask.values,[0,1]).all()
                or not np.array_equal(mask.values,changed)
                or not np.array_equal(f.values[~changed],o.values[~changed])
                or prior.parameters.get("filled")!=int(changed.sum())):
            raise SchemaError("Residual requires actual native per-cell linear gap recovery without changing retained data or extrapolation")
    else:
        changed=o.values<0
        if (not np.isfinite(o).all() or f.attrs.get("series_nonnegative_projected")!=1
                or prior.parameters.get("clipped_values")!=int(changed.sum())
                or not np.array_equal(f.values,np.maximum(o.values,0))):
            raise SchemaError("Residual requires actual nonnegative correction on the modeled grid, not clipped original measurements")
    # Independently observed B supplies either the complete cohort clock or an
    # exact single requested instant; no nearest time or reshaping of stations.
    chosen=np.isin(f.time.values,clock)
    if len(clock)==1 and not bool(changed[chosen].any()):
        raise SchemaError("Measured residual needs actual A numerical recovery or correction at the measured epochs")
    selected=src.sel(time=clock) if len(clock)>1 else src.sel(time=clock[0])
    return replace(context,sources=(replace(bg,dataset=selected),replace(obs,dataset=stations)),
        parameters={**context.parameters,AUDIT:{"actual_hourly_residual_background_producer":op,
            "actual_A_changed_cells_at_B_epochs":int(changed[chosen].sum()),
            "actually_matching_independent_measurement_epochs":len(clock)}})
