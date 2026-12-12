"""A selected native pressure plane is not a surface or a unitless layer index."""
from dataclasses import replace
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected
from .pressure_plane import _pressure_axes,_utc_snapshot,_verified_values,selected_metpy_pressure


def verified_common_pressure(context,datasets):
    # Scope only a real horizontally consumed MetPy scalar pressure plane;
    # ordinary surface features and other variable families are unchanged.
    scoped=[(i,b,f) for i,b in enumerate(context.sources)
            if b.dataset.attrs.get("algorithm_id")=="vertical.metpy"
            for f in b.dataset.data_vars.values()
            if f.dims==("lat","lon") and _pressure_axes(f)]
    if not scoped:
        return None
    if len(scoped)!=1:
        raise SchemaError("Pressure feature stack needs one unambiguous actually selected MetPy pressure plane")
    i,bundle,field=scoped[0]
    source=bundle.dataset
    _,p=selected_metpy_pressure(replace(context,sources=(bundle,),variable=field.name))
    if p is None or p.ndim or not _identity(source) or _protected(source.attrs,field.attrs):
        raise SchemaError("Pressure feature stack needs a live, explicitly selected and unprotected physical MetPy pressure plane")
    unit,value=p.attrs["units"],float(p.item())
    label=source.time.values
    matched,static=[field.name],[]
    for index,other in enumerate(datasets):
        if index==i:
            continue
        for peer in other.data_vars.values():
            if not {"lat","lon"}<=set(peer.dims):
                continue
            if _protected(other.attrs,peer.attrs):
                raise SchemaError("Pressure feature stack cannot use a protected scoring resource")
            axes=_pressure_axes(peer)
            if peer.attrs.get("temporal_semantics")=="static":
                if axes or {"time","z"}&set(peer.coords):
                    raise SchemaError("Pressure feature stack static covariates must not carry a pressure, height or time label")
                static.append(peer.name)
                continue
            if (len(axes)!=1 or axes[0].ndim or axes[0].name!=p.name or "z" in peer.coords
                    or not _identity(other) or _identity(other)==_identity(source)):
                raise SchemaError("Pressure feature stack needs an independent peer explicitly identified at the same scalar physical pressure")
            level,=axes
            _verified_values(level)
            if level.attrs.get("units")!=unit or float(level.item())!=value:
                raise SchemaError("Pressure feature stack peers need the same physical pressure and a matching declared coordinate unit")
            _utc_snapshot(other,peer)
            if other.time.values!=label:
                raise SchemaError("Pressure feature stack peers need the same actual UTC label as the verified physical pressure plane")
            matched.append(peer.name)
    return dict(coordinate=p.name,unit=unit,value=value,actual_UTC=str(label),
                no_height_or_unknown_level_substitution=True,
                matched_physical_channels=sorted(matched),static_not_pressure_matched=sorted(static))
