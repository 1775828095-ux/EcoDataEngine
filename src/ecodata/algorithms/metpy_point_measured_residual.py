"""Keep real model point predictions and interpolate independent sensor residuals."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .metpy_measured_residual import _checked as checked_measured
from .native_nearest_edk import _identity, _protected
from .verified_native_sample_forest import SAMPLE, SAMPLES, native_samples

B="station.metpy_linear"
RESOURCE="metpy_point_independent_observations"
KEY="_executor_point_metpy_linear_residual"
BOUND="_verified_live_point_metpy_measured_residual"
TOKEN=object()


def origins(records,node,context):
    if context.parameters.get(RESOURCE) is None or len(node["parents"])!=1:
        return None
    a=records[node["parents"][0]]
    if a["operation"]!=SAMPLE or len(a["parents"])!=2:
        return None
    original=[records[k] for k in a["parents"]]
    if all(r["operation"]=="source" for r in original):
        return tuple(int(r["parameters"]["source"][6:]) for r in original)
    return None


def bind(context,parent,roots):
    clean={**context.parameters,BOUND:None}
    table=context.parameters.get(RESOURCE)
    if table is None:
        return replace(context,parameters=clean)
    if (len(roots)!=2 or parent.get("algorithm")!=SAMPLE or context.auxiliaries
            or context.validation_reference is not None or context.parameters.get("target_grid") is not None
            or context.parameters.get("station_interpolation_target_grid") is not None
            or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")):
        raise SchemaError("Linear station residual needs the actual live model point product and its independent approved point geometry")
    source,geo=(r.dataset for r in roots)
    live=context.sources[0]
    d=live.dataset
    original=source[context.variable]
    f=d.get(context.variable)
    r=parent.get("report") or {}
    t=f.coords.get("time") if f is not None else None
    proof=r.get(SAMPLES)
    if (f is None or f.dims!=("point",) or t is None or t.dims or t.dtype.kind!="M"
            or len(live.history)!=1 or live.history[-1].method!=SAMPLE
            or live.history[-1].parameters.get(SAMPLES)!=proof
            or r.get("method")!="linear" or not isinstance(proof,dict)
            or proof.get("epoch")!=str(t.values) or proof.get("geometry")!=_identity(geo)
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="point_estimate"
            or _protected(d.attrs,f.attrs) or source.attrs.get("source_id")!=d.attrs.get("source_id")
            or not all(np.array_equal(geo[a],f[a]) for a in ("lat","lon","time"))
            or not all(original.attrs[k]==f.attrs.get(k) for k in ("units","physical_variable"))):
        raise SchemaError("Linear station residual requires the actual verified modeled points, not measured or held points or a detached raster")
    checked=native_samples(replace(context,sources=roots,observations=None),original,d,"linear")
    values=original.interp(lat=geo.lat,lon=geo.lon,method="linear").values
    if checked!=proof or not np.array_equal(values,f.values):
        raise SchemaError("Linear station residual must use the live original model sampling from the approved locations")
    measured=checked_measured(table)
    if (_identity(measured) in {_identity(source),_identity(geo)}
            or not all(np.isfinite(f.values)) or not pd.to_datetime(measured.time).eq(pd.Timestamp(t.values)).all()
            or set(measured.unit)!={f.attrs["units"]} or set(measured.variable)!={f.attrs["physical_variable"]}):
        raise SchemaError("Linear station residual needs independent actual measured rows with same quantity, units and verified UTC")
    for axis,col in (("lat","latitude"),("lon","longitude")):
        if not measured[col].between(float(original[axis].min()),float(original[axis].max())).all():
            raise SchemaError("Linear station residual cannot extrapolate model values to out-of-coverage instruments")
    baseline=original.interp(lat=xr.DataArray(measured.latitude.to_numpy(),dims="site"),
                            lon=xr.DataArray(measured.longitude.to_numpy(),dims="site"),method="linear")
    if not np.isfinite(baseline).all():
        raise SchemaError("Linear station residual needs finite live model support at the real measured stations")
    residual=measured.copy(deep=True)
    residual["value"]=measured.value.to_numpy()-baseline.values
    residual.attrs.update(time_basis="UTC",temporal_semantics="instantaneous")
    return replace(context,observations=residual,
                   parameters={**clean,"paired_target":True,"observation_crs":"EPSG:4326",BOUND:TOKEN})


def finish(context,output,source,epoch,outside,report):
    if context.parameters.get(BOUND) is not TOKEN:
        return None
    values=output[context.variable]
    prior=source[context.variable]
    if (values.dims!=("point",) or not np.array_equal(values.point,prior.point)
            or any(not np.array_equal(values[a],prior[a]) for a in ("lat","lon"))
            or epoch is None or outside.any() or not np.isfinite(values).all()):
        raise SchemaError("Linear measured residual must be inside its independent measured hull on the actual A query points")
    unit=prior.attrs["units"]
    diagnostics={
        "metpy_point_live_background":(prior.values,"Model background component of the returned point estimate"),
        "metpy_point_measured_residual":(values.values.copy(),"Interpolated correction component of the returned point estimate"),
    }
    for name,(data,description) in diagnostics.items():
        output[name]=("point",data,dict(units=unit,long_name=description,source_role="model_diagnostic",
                                         ecodata_resource_provenance="model_diagnostic"))
    # Adding components rebuilds the Dataset variable mapping. Bind the
    # links to the actual exported field, not the earlier DataArray view.
    values=output[context.variable]
    links=[name for attrs in (prior.attrs,values.attrs)
           for name in str(attrs.get("ancillary_variables") or "").split()
           if name!=context.variable and name in output.data_vars]
    values.attrs["ancillary_variables"]=" ".join(dict.fromkeys([*links,*diagnostics]))
    values.values+=prior.values
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    for meta in (output.attrs,values.attrs):
        meta.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                    point_measurements_created=False,areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                    spatial_support_basis="actual modeled point samples plus linear interpolation of independent measured residual")
    return {**report,"parent_input_role":"live_modeled_query_values","parent_numeric_values_used":True,
                   "independent_measured_residual_on_same_original_points":True}
