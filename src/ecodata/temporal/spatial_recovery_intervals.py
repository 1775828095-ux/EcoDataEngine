"""Describe actual native spatial gap contributions to new interval means."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError


def retain_nearest_recovered_areas(data, output, variable, source_bounds, target_bounds):
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

    source=data.dataset
    report=data.history[-1].parameters
    field=source[variable]
    result=output[variable]
    name=report.get("areal_recovery_mask")
    mask=source.get(name)
    if (name!="grid_gap_recovered" or mask is None or mask.dtype.kind not in "biu"
            or field.dims!=("time","lat","lon") or mask.dims!=field.dims
            or result.dims!=field.dims or not _utc_declared(source,field)
            or not np.isin(mask.values,[0,1]).all()
            or int(mask.sum())!=report.get("recovered_area_cells")
            or np.isnat(source_bounds).any() or np.isnat(target_bounds).any()
            or any(not source[axis].equals(output[axis]) for axis in ("lat","lon"))):
        raise SchemaError("Actual recovered area-estimate interval resampling needs its original valid binary spatial recovery and UTC support")
    in_axis="spatial_recovery_input_time"
    native="spatial_gap_recovery_input_cells"
    evidence="interval_spatial_recovered_cell_contribution"
    input_bounds="spatial_recovery_input_time_bounds"
    if any(name in source or name in output for name in (in_axis,native,evidence,input_bounds)):
        raise SchemaError("Interval resampling cannot overwrite earlier spatial recovery evidence")
    a0,a1=source_bounds.T
    b0,b1=target_bounds.T
    start=np.searchsorted(a1,b0,side="right")
    stop=np.searchsorted(a0,b1,side="left")
    values=np.asarray(mask,dtype=bool)
    used=np.zeros(result.shape,dtype="uint8")
    for i,(left,right) in enumerate(zip(start,stop)):
        if right>left:
            used[i]=np.any(values[left:right],axis=0)&np.isfinite(result.values[i])
    output[native]=mask.rename(time=in_axis).astype("uint8").assign_attrs(
        provenance="source spatial recovery on actual original UTC intervals, not the output interval axis")
    output[input_bounds]=((in_axis,"spatial_recovery_input_bound"),source_bounds)
    output[in_axis].attrs["bounds"]=input_bounds
    output[in_axis].encoding.pop("bounds",None)
    for axis in ("lat","lon"):
        key=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if key and key in source:
            output[key]=source[key]
            output[axis].attrs["bounds"]=key
    output[evidence]=xr.DataArray(used,dims=result.dims,coords=result.coords,
        attrs=dict(provenance="source spatial recovery contributed with positive temporal overlap to this finite interval value"))
    output[variable].attrs.update(input_spatial_recovery_mask=native,
                                  spatial_recovery_contribution_mask=evidence)
