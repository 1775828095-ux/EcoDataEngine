"""Do not extrapolate a verified instantaneous Visible bridge onto unrelated dates."""
import numpy as np
import pandas as pd

_LIVE_BRIDGES={"bridge.select_time","bridge.points_to_grid"}


def _brackets(clock, targets):
    labels=clock.values
    right=np.searchsorted(labels,targets,side="left")
    if (right==len(labels)).any() or targets[0]<labels[0]:
        raise ValueError("Visible requires real UTC brackets for every fine anchor and requested instant")
    left=np.where(labels[right]==targets,right,right-1)
    return [[str(a),str(b)] for a,b in zip(labels[left],labels[right])]


def checked_visible_bridge_clocks(context, fine_index, targets):
    from .raster_reconstruction_task import _utc_declared

    fine,coarse=(context.sources[i] for i in (fine_index,1-fine_index))
    f_record=fine.history[-1] if fine.history else None
    if not f_record:
        return None
    clip = (f_record.method=="constraint.series_nonnegative"
            and fine.dataset[context.variable].attrs.get("physical_variable")=="fractional_vegetation_cover")
    if f_record.method not in _LIVE_BRIDGES and not clip:
        return None
    if clip:
        field=fine.dataset[context.variable]
        clipped=f_record.parameters.get("clipped_values")
        if (context.model_constraints.get("nonnegative") is not True
                or type(clipped) is not int or not 0<=clipped<=field.size
                or field.attrs.get("units")!="1" or bool(((field<0.) | (field>1.)).any())
                or any(field.attrs.get(k) for k in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
            raise ValueError("Visible needs actual authorized native FVC projection without untracked repair or uncertainty")
    if any(ds.dataset[context.variable].attrs.get("temporal_semantics")!="instantaneous" for ds in (fine,coarse)):
        raise ValueError("Visible bridge interpolation may only use two true instantaneous UTC supports; interval means require an explicit interval operator")
    if (not context.parameters.get("residual_strength",0)>0
            or not all(isinstance(v,str) and len(v)>12 and ":" in v for v in targets)):
        raise ValueError("Visible needs a positive fine contribution and explicit actual UTC target timestamps")
    refs=[q.dataset.attrs.get("source_id") for q in (fine,coarse)]
    if (any(not isinstance(x,str) or not x.strip() for x in refs)
            or refs[0].strip().casefold()==refs[1].strip().casefold()):
        raise ValueError("Visible bridge requires separately identified fine and coarse model sources")
    first=fine.dataset[context.variable]
    clocks=[]
    coarse_only_centres=0
    for i,q in enumerate((fine,coarse)):
        ds=q.dataset; field=ds[context.variable]; labels=field.time
        known=np.isfinite(field.values)
        finite_or_fixed_unsampled=bool(known.all())
        if i==0 and f_record.method=="bridge.points_to_grid" and not finite_or_fixed_unsampled:
            # A spatial bridge may only restore locations inside its actual
            # footprint. This static unsupported part is coarse-only at
            # every epoch; never use distant dates to fill fine detail.
            finite_or_fixed_unsampled=bool((known==known[0]).all() and known[0].sum()>=3
                                          and not np.isinf(field.values).any())
            coarse_only_centres=int((~known[0]).sum())
        if (field.dims!=("time","lat","lon") or not (0<field.size<=2_000_000)
                or set(field.coords)!=set(field.dims) or labels.dtype.kind!="M"
                or not _utc_declared(ds,field) or labels.attrs.get("bounds") or labels.encoding.get("bounds")
                or {"time_bounds","time_bnds"}&set(ds.variables) or not finite_or_fixed_unsampled
                or ds.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}
                or any(not field.attrs.get(k) or field.attrs[k]!=first.attrs.get(k)
                       for k in ("physical_variable","physical_definition","units"))):
            raise ValueError("Visible bridge needs independently sourced finite physical model values on one verified UTC clock per raster")
        time=pd.DatetimeIndex(labels.values)
        if len(time)<2 or time.hasnans or not time.is_unique or not time.is_monotonic_increasing:
            raise ValueError("Visible bridge accepts only ordered native actual UTC labels")
        clocks.append(time)
    q=pd.DatetimeIndex(targets)
    if (len(q)<2 or not q.is_unique or q.hasnans or q.tz is not None or not q.is_monotonic_increasing
            or len(q)*first.sizes["lat"]*first.sizes["lon"]>2_000_000
            or len(q)+len(clocks[0])>8192):
        raise ValueError("Visible requires a bounded ordered set of real requested UTC instants")
    fine_clock,coarse_clock=clocks
    both=fine_clock.union(q).sort_values()
    return dict(verified_bridge_fine_origin=f_record.method,coarse_reference_source_id=refs[1],
                verified_actual_utc_overlap_without_extrapolation=True,coarse_only_unsampled_fine_centres=coarse_only_centres,
                fine_target_donor_utc=_brackets(fine_clock,q.values),
                coarse_reference_query_utc=[str(x) for x in both.values],
                coarse_reference_donor_utc=_brackets(coarse_clock,both.values))
