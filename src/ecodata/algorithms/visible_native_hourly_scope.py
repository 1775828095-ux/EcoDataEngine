"""Bounded exact two-source instantaneous raster receipts for visible anchors."""
import numpy as np
import pandas as pd

KEY = "_verified_visible_native_linear_successor"
UNIT_KEY = "_verified_visible_instantaneous_unit_successor"
DETAIL_KEY = "_verified_live_detail_before_independent_visible"
MAX_VALUES = 2_000_000


def checked_visible_clocks(context, fine_index, targets):
    from .raster_reconstruction_task import _utc_declared, grid_edges

    fine, coarse = (context.sources[j] for j in (fine_index,1-fine_index))
    event = fine.history[-1] if fine.history else None
    mode = None
    if event is not None and event.parameters.get("native_hourly_grid") is True:
        if event.method=="baseline.temporal_nearest":
            mode="nearest"
        elif event.method in {"baseline.temporal_ffill","baseline.temporal_linear"}:
            mode=event.method.removeprefix("baseline.temporal_")
            if (event.parameters.get("method")!=mode or event.parameters.get("temporal_extrapolation") is not False
                    or event.parameters.get("retained_values_unchanged") is not True):
                raise ValueError(f"Visible requires actual bounded {mode} recovery that preserved original modeled values")
    successor = context.parameters.get(KEY) is True
    instant_units = context.parameters.get(UNIT_KEY) is True and any(
        b.dataset[context.variable].attrs.get("temporal_semantics")=="instantaneous" for b in (fine,coarse))
    detail=context.parameters.get(DETAIL_KEY)
    if detail is not None:
        from .native_nearest_edk import _identity,_protected
        from .spatiotemporal_detail import Reconstruction

        receipt=detail.get("receipt") or {}
        origin=detail.get("original_recipe")
        current=fine.dataset
        other=coarse.dataset
        if (not isinstance(origin,Reconstruction) or receipt.get("reference_used") is not False
                or receipt.get("coarse_constraint")!="exact declared cell-mean operator"
                or current.attrs.get("data_role")!="spatiotemporal_reconstruction"
                or not _identity(other) or _identity(other) in {_identity(current),_identity(origin.coarse),_identity(origin.fine)}
                or _protected(current.attrs,current[context.variable].attrs,other.attrs,other[context.variable].attrs)):
            raise ValueError("Visible after Detail needs the actual live area stage plus a separate non-scoring coarse source")
    if mode is None and not successor and not instant_units and detail is None:
        return None
    if not context.parameters.get("residual_strength", 0)>0:
        raise ValueError("Actual visible native anchors need nonzero contribution, not a coarse-only identity")
    sources = (fine.dataset,coarse.dataset)
    ids = [d.attrs.get("source_id") for d in sources]
    if any(not isinstance(x,str) or not x.strip() for x in ids) or ids[0].strip().casefold()==ids[1].strip().casefold():
        raise ValueError("Visible native anchors need independently identified fine and coarse sources")
    names = ("physical_variable","physical_definition","units")
    a,b = [d[context.variable] for d in sources]
    if any(not a.attrs.get(k) or a.attrs[k]!=b.attrs.get(k) for k in names):
        raise ValueError("Visible native anchors need the same actual quantity and native physical unit")
    if any(key in field.attrs for field in (a,b) for key in ("ancillary_variables","uncertainty_variable","visible_nearest_input_mask","visible_ffill_input_mask","visible_linear_input_mask")) or (
            "recovery_mask" in b.attrs or mode is None and "recovery_mask" in a.attrs):
        raise ValueError("Visible native anchors cannot discard unreviewed original time-local provenance")
    clocks=[]
    for ds, field in zip(sources,(a,b)):
        t=field.time
        if (field.dims!=("time","lat","lon") or set(field.coords)!=set(field.dims) or field.size>MAX_VALUES
                or ds.attrs.get("crs")!="EPSG:4326" or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
                or field.attrs.get("temporal_semantics")!="instantaneous"
                or t.dtype.kind!="M" or not _utc_declared(ds,field)
                or any(k in ds for k in ("time_bounds","time_bnds")) or t.attrs.get("bounds") or t.encoding.get("bounds")
                or not np.isfinite(field.values).all()):
            raise ValueError("Visible native anchors need finite separately verified UTC instantaneous rasters")
        for axis in ("lat","lon"):
            if ds is fine.dataset:
                key=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
                if not key or key not in ds:
                    raise ValueError("Visible native anchors must retain the original fine grid cell geometry")
            grid_edges(ds,axis)
        c=pd.DatetimeIndex(t.values)
        if len(c)<2 or c.hasnans or not c.is_unique or not c.is_monotonic_increasing:
            raise ValueError("Visible native anchors need distinct actual UTC donor dates")
        clocks.append(c)
    if (not all(isinstance(date,str) and len(date)>12 and ":" in date for date in targets)
            or len(targets)*a.sizes["lat"]*a.sizes["lon"]>MAX_VALUES):
        raise ValueError("Visible native anchors need bounded explicitly labelled UTC target instants")
    wished=pd.DatetimeIndex(targets)
    native,other=clocks
    if (wished.hasnans or wished.tz is not None or not wished.is_unique or not wished.is_monotonic_increasing
            or len(wished)<2 or any(wished[0]<clock[0] or wished[-1]>clock[-1] for clock in clocks)
            or native[0]<other[0] or native[-1]>other[-1]):
        raise ValueError("Visible native anchors and requests must be bracketed by both actual UTC model sources")
    for axis, requested in (("lat",context.target_lat),("lon",context.target_lon)):
        if requested is not None and not np.array_equal(requested,a[axis]):
            raise ValueError("Visible native anchors must keep the original fine grid for this new time scope")
        if b[axis].values[0]>a[axis].values[0] or b[axis].values[-1]<a[axis].values[-1]:
            raise ValueError("Visible native coarse source must genuinely cover the fine grid")
    mask=None
    if mode is not None:
        name=a.attrs.get("recovery_mask")
        mask=fine.dataset.get(name)
        if (event.parameters.get("exact_hourly_UTC") is not True or event.parameters.get("per_original_cell") is not True
                or event.parameters.get("filled",0)<1 or mask is None or mask.dims!=a.dims
                or mask.dtype.kind not in "biu" or not np.isin(mask.values,[0,1]).all()
                or int(mask.sum())!=event.parameters["filled"]):
            raise ValueError(f"Visible native anchors need actual per-cell {mode} recovery on its original UTC clock")
    if successor and (len(wished)<3 or not np.all(np.diff(wished.values)==np.timedelta64(1,"h"))):
        raise ValueError("A separate native linear successor needs complete actual hourly visible estimates")
    return native, wished, mask, ids, mode


def record_visible(context, ds, evidence):
    if evidence is None:
        return {}
    native, wished, mask, identities, mode=evidence
    field=ds[context.variable]
    if not np.array_equal(ds.time.values,wished.values):
        raise ValueError("Visible native anchors did not emit their actual verified UTC labels")
    ds.time.attrs.update(time_basis="UTC",timezone="UTC")
    detail=dict(verified_native_visible_UTC_source_ids=identities, verified_native_visible_bracketing=True)
    if mask is not None:
        source_axis=f"visible_{mode}_original_hour"
        retained=f"visible_{mode}_original_recovered_cells"
        influenced=f"visible_{mode}_recovered_anchor_contribution"
        if any(name in ds for name in (source_axis,retained,influenced)):
            raise ValueError(f"Visible native {mode} recovery cannot overwrite existing provenance")
        end=native.searchsorted(wished,side="left")
        start=np.where(native.take(end)==wished,end,end-1)
        used=np.asarray(mask.values,dtype=bool)
        ds[retained]=mask.rename({"time":source_axis}).astype("uint8")
        ds[influenced]=(field.dims,(used[start]|used[end]).astype("uint8"))
        field=ds[context.variable]
        field.attrs.pop("recovery_mask",None)
        field.attrs.update({f"visible_{mode}_input_mask":retained,f"visible_{mode}_contribution_mask":influenced})
        detail[f"visible_actual_native_{mode}_donor_mask"]=influenced
    return detail
