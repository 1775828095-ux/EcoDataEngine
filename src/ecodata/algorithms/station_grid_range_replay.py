"""Exact native rain-model range projection before a separate station fit."""
import numpy as np

from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED

OPERATION = "constraint.declared_range_projection"
CONSUMERS = {"fusion.station_grid_monthly_ratio", "fusion.station_grid_affine", "fusion.station_grid_ratio"}
BINDING = "reviewed_station_grid_declared_range"
RECEIPT = "checked_native_daily_physical_range_projection"


def settings(params):
    bounds = params.get("target_valid_range")
    if (set(params)!={"target_valid_range"} or not isinstance(bounds, (list,tuple))
            or len(bounds)!=2 or any(type(v) not in (int,float) or not np.isfinite(v) for v in bounds)
            or bounds[0]!=0 or bounds[1]<=0):
        raise ValueError("Station range replay requires one explicit nonnegative physical model range in mm/day")
    return tuple(float(v) for v in bounds)


def verified_original(raw, variable, bounds):
    from .station_grid_workflow import check_projection_grid

    checked=check_projection_grid(raw,variable)
    f=checked[variable]
    if (not _identity(checked) or _protected(checked.attrs,f.attrs)
            or any(label in checked and np.isin(np.char.lower(np.char.strip(
                    np.asarray(checked[label]).astype(str))),list(_PROTECTED)).any()
                    for label in _ROLE_LABELS)
            or f.attrs.get("spatial_semantics")!="grid_estimate" or f.size>2_000_000
            or f.attrs.get("recovery_mask") or any(a.get(k) for a in (checked.attrs,f.attrs)
                     for k in ("algorithm_id","bias_adjustment_applied","calibration_signature","fusion_method"))
            or not bool(np.isfinite(f).all())):
        raise ValueError("Range replay requires the finite original daily model-centre precipitation, never measured, recovered, protected or preprocessed data")
    # Use the same unit-bearing declared model validity range in both archives.
    # A requested upper cap is not proof that a genuine heavy-rain value is wrong.
    declared=(f.attrs.get("model_projection_min"),f.attrs.get("model_projection_max"))
    if (any(not isinstance(v,(int,float,np.integer,np.floating)) or not np.isfinite(v) for v in declared)
            or tuple(float(v) for v in declared)!=bounds or not f.attrs.get("model_projection_basis")):
        raise ValueError("Current and earlier model must declare the identical approved physical validity range")
    return checked


def proof(raw, out, gauge, variable, bounds, *, current):
    from .station_grid_workflow import _METADATA

    a,b=raw[variable],out[variable]
    if (a.dims!=b.dims or any(not a.indexes[d].equals(b.indexes[d]) for d in a.dims)
            or any(a.attrs.get(k)!=b.attrs.get(k) for k in _METADATA)
            or _identity(raw)!=_identity(out) or not np.array_equal(raw.time_bounds,out.time_bounds)):
        raise ValueError("Native range projection changed the verified physical quantity, identity or UTC/grid support")
    changed_station_days=station_changes(raw,out,gauge,variable,current=current)
    count=0
    for start in range(0,a.sizes["time"],64):
        block=slice(start,start+64)
        x,y=a.isel(time=block).values,b.isel(time=block).values
        if not np.array_equal(np.clip(x,*bounds),y):
            raise ValueError("Actual A output is not the exact original model projection at the declared bounds")
        count+=int(np.count_nonzero(x!=y))
    return dict(changed_model_cells=count,changed_station_days=changed_station_days)


def station_changes(raw,out,gauge,variable,*,current,dry_only=False):
    """Count only actual samples, excluding original occupied station days."""
    a,b=raw[variable],out[variable]
    sites=[np.flatnonzero(np.isclose(raw[axis].values,float(gauge[axis].item()),rtol=0,atol=1e-8))
           for axis in ("lat","lon")]
    if any(len(s)!=1 for s in sites):
        raise ValueError("Native model replay needs the same station at an actual unique model centre")
    positions=raw.indexes["time"].get_indexer(gauge.time.values)
    if np.any(positions<0) or not np.array_equal(raw.time_bounds.values[positions],gauge.time_bounds):
        raise ValueError("Native model replay needs identical actual model and station UTC daily intervals")
    native=a.values[positions,int(sites[0][0]),int(sites[1][0])]
    actual=b.values[positions,int(sites[0][0]),int(sites[1][0])]
    station_changed=((native>0.) & (actual==0.)) if dry_only else (native!=actual)
    if current:
        station_changed &= np.isnan(gauge[variable].values[:,0,0])
    if not np.any(station_changed):
        raise ValueError("Model replay did not change any actually used model sample at the intended station")
    return int(station_changed.sum())
