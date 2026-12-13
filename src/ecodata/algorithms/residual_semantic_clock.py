"""Verify a real native residual sequence before it acquires new time samples."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared,grid_edges


def finish(context,output):
    source,=context.sources
    last=source.history[-1] if source.history else None
    if last is None or last.method!="fusion.residual" or not last.parameters.get("measured_observation_parent_used"):
        return output,{}
    d=source.dataset;field=d[context.variable];new=output[context.variable]
    native_intervals=last.parameters.get("original_measured_and_modeled_native_intervals") is True
    if native_intervals:
        from .semantic_interval_residual import bounds

        original,goal=bounds(d,field),bounds(output,new)
        n=len(original)//len(goal)
        if (n<2 or n*len(goal)!=len(original)
                or not np.array_equal(goal[:,0],original[::n,0]) or not np.array_equal(goal[:,1],original[n-1::n,1])
                or not all(np.array_equal(new[k],field[k]) for k in ("lat","lon"))
                or not np.allclose(new.values,field.values.reshape(len(goal),n,*field.shape[1:]).mean(axis=1),rtol=0,atol=1e-9)):
            raise SchemaError("Residual aggregation must use only whole real original station-supported native intervals")
    elif (field.dims!=("time","lat","lon") or new.dims!=field.dims or field.time.size<2
            or last.parameters.get("observation_epochs")!=field.time.size or not _utc_declared(d,field)
            or field.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in d
            or field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
            or not np.all(new.time.values>=field.time.values[0]) or not np.all(new.time.values<=field.time.values[-1])
            or not all(np.array_equal(new[k],field[k]) for k in ("lat","lon"))):
        raise SchemaError("Residual temporal resampling needs actual measured-supported UTC instants and cannot invent intervals, locations or time extrapolation")
    for axis in ("lat","lon"):
        name=d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds")
        if not name:
            continue
        if name not in d:
            raise SchemaError("Residual resampling has a declared grid footprint without original native bounds")
        old=d[name]
        if "time" in old.dims:
            low=old.isel(time=0,drop=True)
            if not np.all(old.transpose("time",...).values==low.values):
                raise SchemaError("Residual temporal resampling requires an unchanged original spatial footprint")
            old=low
        output[name]=old
        output[axis].attrs.update(d[axis].attrs,bounds=name)
        grid_edges(output,axis)
    output.time.attrs.update({k:v for k,v in field.time.attrs.items() if k in {"time_basis","timezone","standard_name","axis"}})
    roles=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    output.attrs.update(roles)
    output[context.variable].attrs.update(roles)
    if native_intervals:
        return output,dict(verified_actual_residual_native_intervals=len(original),
                           verified_new_full_UTC_interval_means=len(goal),created_measured_values=False)
    count=int((~np.isin(new.time.values,field.time.values)).sum())
    return output,dict(verified_residual_native_UTC_instants=field.time.size,new_modeled_UTC_instants=count,
                       declared_original_spatial_support_preserved=True,created_measured_values=False)
