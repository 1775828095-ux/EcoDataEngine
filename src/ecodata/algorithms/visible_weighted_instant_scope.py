"""A live inverse-variance background must cover the actual residual query."""
import numpy as np
import pandas as pd
from pyproj import CRS

from .raster_reconstruction_task import _utc_declared


def checked_visible_weighted_instants(context, fine_index, targets):
    # A file claiming to be fused is not an execution receipt, and a pressure
    # plane or interval total needs a different scientific contract.
    fine, coarse = (context.sources[k] for k in (fine_index, 1-fine_index))
    event = fine.history[-1] if fine.history else None
    if not event or event.method != "fusion.uncertainty_weighted":
        return None
    from .pressure_plane import _pressure_axes
    from .station_series import _not_protected

    field, peer = (b.dataset[context.variable] for b in (fine, coarse))
    if field.attrs.get("temporal_semantics") != "instantaneous":
        # Preserve existing verified interval-specific constraints; a
        # weighted mean calendar must not be interpreted as a new instant.
        raise ValueError("Weighted visible residual requires actual UTC instants, not previously weighted means or totals over intervals")
    contributors = event.parameters.get("direct_weighted_source_identities")
    roots = [b.dataset.attrs.get("source_id") for b in (fine, coarse)]
    if (not isinstance(contributors, (tuple, list)) or len(contributors) < 2
            or event.parameters.get("source_count") != len(contributors)
            or any(not isinstance(v, str) or not v.strip() for v in (*roots, *contributors))
            or roots[0] != contributors[0]
            or len({v.strip().casefold() for v in contributors}) != len(contributors)
            or roots[1].strip().casefold() in {v.strip().casefold() for v in contributors}):
        raise ValueError("Weighted visible residual needs distinct actual inverse-variance contributors and a separate identified coarse source")
    if not context.parameters.get("residual_strength", 0) > 0:
        raise ValueError("Weighted visible residual cannot count a coarse-only result")
    if any(not field.attrs.get(k) or field.attrs[k] != peer.attrs.get(k)
           for k in ("physical_variable", "physical_definition", "units")):
        raise ValueError("Weighted visible residual needs the same actual quantity and unit at both spatial scales")
    if not all(isinstance(t, str) and len(t)>12 and ":" in t for t in targets):
        raise ValueError("Weighted visible residual needs explicitly dated UTC instants")
    try:
        wanted = pd.DatetimeIndex(targets)
    except (ValueError,TypeError,OverflowError) as error:
        raise ValueError("Weighted visible residual UTC request is invalid") from error
    if (len(wanted)<2 or wanted.hasnans or wanted.tz is not None
            or not wanted.is_unique or not wanted.is_monotonic_increasing
            or len(wanted) * field.sizes["lat"] * field.sizes["lon"]>2_000_000):
        raise ValueError("Weighted visible residual needs an ordered bounded set of distinct explicit UTC instants")
    clocks=[]
    for bundle, values in ((fine,field),(coarse,peer)):
        ds=bundle.dataset
        _not_protected(ds,values)
        t=values.time
        if (values.dims != ("time","lat","lon") or set(values.coords)!=set(values.dims)
                or _pressure_axes(values) or "z" in ds.coords
                or values.size>2_000_000 or not np.isfinite(values).all()
                or not ds.attrs.get("crs") or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_epsg(4326))
                or ds.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}
                or values.attrs.get("temporal_semantics")!="instantaneous"
                or not _utc_declared(ds,values) or t.dtype.kind!="M"
                or t.attrs.get("bounds") or t.encoding.get("bounds")
                or {"time_bounds","time_bnds"} & set(ds.variables)):
            raise ValueError("Weighted visible residual needs separately verified finite surface rasters of actual UTC instants")
        clock=pd.DatetimeIndex(t.values)
        if (len(clock)<2 or clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing
                or wanted[0]<clock[0] or wanted[-1]>clock[-1]):
            raise ValueError("Weighted visible residual targets need bracketing by both actual UTC clocks")
        clocks.append(clock)
    if clocks[0][0]<clocks[1][0] or clocks[0][-1]>clocks[1][-1]:
        raise ValueError("Weighted fine anchors need bracketing by the actual independent coarse UTC clock")
    for axis, labels in (("lat",context.target_lat),("lon",context.target_lon)):
        a,b=field[axis].values,peer[axis].values
        labels=np.asarray(labels,dtype=float)
        if (labels.ndim!=1 or len(labels)<2 or not all(len(x)>=2 and np.isfinite(x).all()
                and np.all(np.diff(x)>0) for x in (a,b,labels))
                or b[0]>a[0] or b[-1]<a[-1] or labels[0]<a[0] or labels[-1]>a[-1]):
            raise ValueError("Weighted visible residual needs actual coarse coverage of its fine grid and targets")
    return dict(verified_weighted_fine_contributors=list(contributors),
                verified_independent_weighted_visible_coarse=roots[1],
                verified_weighted_visible_UTC_bracketing=True,
                weighted_input_sigma_not_a_new_residual_product_uncertainty=True)
