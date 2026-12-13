"""Live modeled donor roles for the exact regional missing-value fallback."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .station_rf_native_roles import A as WEATHER, BACKGROUND, JOINT, CLOCK, _is_surface

DETAIL="fusion.spatiotemporal_detail"
ORDINARY3D="station.pykrige_ordinary3d"
DONORS={WEATHER,BACKGROUND,JOINT,DETAIL,ORDINARY3D}
MASK="verified_modeled_fallback_mask"


def _declared_model(ds, f):
    roles={str(attrs[key]).strip().casefold() for attrs in (ds.attrs,f.attrs)
           for key in ("source_role","ecodata_resource_provenance") if attrs.get(key)}
    partitions={"split","partition","data_split","dataset_split"} | set(_ROLE_LABELS)
    if (_protected(ds.attrs,f.attrs) or any(_PROTECTED & {
              str(value).strip().casefold() for value in np.asarray(ds[key]).ravel()}
              for key in partitions if key in ds)):
        return False
    return bool(roles) and roles <= {"model","simulation","forecast","model_estimate"}


def _bounds(ds, f):
    from .raster_reconstruction_task import _utc_declared

    t=f.time
    name=t.attrs.get("bounds") or t.encoding.get("bounds")
    data=ds.get(name)
    if (t.dims!=("time",) or t.dtype.kind!="M" or not _utc_declared(ds,f) or data is None
            or data.dtype.kind!="M" or data.dims[:1]!=("time",) or data.shape!=(t.size,2)
            or np.isnat(t.values).any() or np.isnat(data.values).any()
            or not np.all(t.values[1:]>t.values[:-1])):
        raise SchemaError("Modeled detail fallback requires original bounded UTC intervals")
    lo,hi=data.values.T
    if not np.all((lo<hi)&(lo<=t.values)&(t.values<=hi)) or not np.all(hi[:-1]<=lo[1:]):
        raise SchemaError("Modeled detail fallback requires valid original non-overlapping UTC intervals")
    return data.values


def checked_modeled_fallback(context,index):
    primary,donor=context.sources[index],context.sources[1-index]
    event=donor.history[-1] if donor.history else None
    if event is None or event.method not in DONORS:
        return None
    a,b=primary.dataset,donor.dataset;av,bv=a[context.variable],b[context.variable]
    aid,bid=_identity(a),_identity(b)
    if (not _declared_model(a,av) or not _declared_model(b,bv)
            or not aid or not bid or aid==bid or (a.attrs.get("workflow_member_token")
                and a.attrs["workflow_member_token"]==b.attrs.get("workflow_member_token"))):
        raise SchemaError("Modeled fallback requires separate non-protected model sources; it cannot write modeled values as original measurements")
    if (a.attrs.get("crs")!="EPSG:4326" or b.attrs.get("crs")!="EPSG:4326"
            or any(not av.attrs.get(k) or av.attrs.get(k)!=bv.attrs.get(k)
                   for k in ("physical_variable","units","temporal_semantics","spatial_semantics","physical_definition"))
            or not all(np.array_equal(av[axis],bv[axis]) for axis in ("lat","lon","time"))
            or np.isinf(av.values).any() or not np.isfinite(bv.values).all()):
        raise SchemaError("Modeled fallback requires identical original UTC/geometry and consistent physical quantity, semantics and units")
    if event.method==ORDINARY3D:
        from .pressure_plane import _utc_snapshot

        pa,pb=_utc_snapshot(a,av),_utc_snapshot(b,bv)
        levels=(av.coords.get("z"),bv.coords.get("z"))
        datum=event.parameters.get("verified_metre_vertical_datum")
        r=event.parameters
        if (any(f.dims!=("z","lat","lon") or f.time.ndim or f.time.dtype.kind!="M"
                or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("spatial_semantics")!="point_estimate"
                for f in (av,bv))
                or any("time_bounds" in q or "time_bnds" in q or q.time.attrs.get("bounds")
                       or q.time.encoding.get("bounds") for q in (a,b))
                or not datum or any(z is None or z.dims!=("z",) or z.attrs.get("units")!="m" or
                   z.attrs.get("vertical_datum")!=datum or len(z)<2 or not np.isfinite(z).all()
                   or not (np.diff(z)>0).all() for z in levels)
                or any(q.attrs.get("vertical_datum",datum)!=datum for q in (a,b))
                or not np.array_equal(*levels) or r.get("target_elevations_m")!=bv.z.values.tolist()
                or pa!=pb or r.get("verified_observation_epoch")!=str(bv.time.values)
                or r.get("test_used_for_fitting") is not False or r.get("dropped_records")!=0
                or r.get("outside_station_hull_fraction")!=0 or r.get("training_count",0)<8):
            raise SchemaError("Live Ordinary3D fallback needs verified matching true metre heights, vertical datum, identical UTC and actual in-hull station fit")
        return dict(verified_modeled_fallback_donor=event.method,filled_values_are_model_estimates=True,
                    actual_modeled_donor_source_id=bid,actual_original_modeled_primary_source_id=aid,
                    verified_metre_vertical_datum=datum,target_elevations_m=bv.z.values.tolist(),
                    vertical_interpolation=False,actual_selected_utc=str(bv.time.values))
    if event.method==DETAIL:
        if (av.dims!=("time","lat","lon") or bv.dims!=av.dims or bv.attrs["spatial_semantics"]!="cell_mean"
                or bv.attrs["temporal_semantics"] not in {"interval_mean","accumulation","interval_total"}
                or event.parameters.get("coarse_constraint")!="exact declared cell-mean operator"
                or event.parameters.get("reference_used") is not False
                or event.parameters.get("verified_original_collocated_utc_detail") is not True
                or not np.array_equal(_bounds(a,av),_bounds(b,bv))):
            raise SchemaError("Modeled detail fallback requires live area consistency and identical genuine original UTC intervals")
    elif (not _is_surface(a,av) or not _is_surface(b,bv)
            or bv.attrs.get("spatial_semantics")!="grid_estimate"
            or event.parameters.get(CLOCK)!=str(bv.time.values)
            or event.parameters.get("verified_distinct_same_utc_model_covariates") is not True
            or event.parameters.get("estimated_at_grid_centres_not_measured") is not True):
        raise SchemaError("Modeled RF fallback requires a live verified same-UTC center estimate, distinct original model and independent fit inputs")
    return dict(verified_modeled_fallback_donor=event.method,filled_values_are_model_estimates=True,
                actual_modeled_donor_source_id=bid,actual_original_modeled_primary_source_id=aid)
