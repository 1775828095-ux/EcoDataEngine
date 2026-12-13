"""Apply the actual native nonnegative kernel to one verified model pressure."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.engines.units import UnitEngine
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from . import pressure_median
from .dag import DAGError

A="vertical.metpy"
B="raster_task.nonnegative"
_MASS_QUANTITIES=frozenset({"pm25","pm2.5","pm10","pm2p5_mass_concentration","pm10_mass_concentration",
    "surface_mass_concentration_pm25","mass_concentration_of_pm2p5_ambient_aerosol_in_air",
    "mass_concentration_of_pm2p5_ambient_aerosol_particles_in_air",
    "mass_concentration_of_pm10_ambient_aerosol_particles_in_air"})


def documented_model_floor(context):
    """A local approved concentration graph can use a physically declared zero floor."""
    if context.model_constraints.get("nonnegative") is not None or len(context.sources)!=1:
        return context
    source=context.sources[0].dataset
    field=source.get(context.variable)
    floor=field.attrs.get("ecodata_model_output_minimum") if field is not None else None
    if (field is not None and field.attrs.get("physical_variable","").strip().casefold() in _MASS_QUANTITIES
            and source.attrs.get("source_role") in {"forecast","simulation","model_estimate"}
            and isinstance(floor,(int,float,np.number)) and not isinstance(floor,(bool,np.bool_)) and floor==0
            and UnitEngine.parse(field.attrs.get("units")).dimensionality==UnitEngine.parse("ug/m3").dimensionality):
        return replace(context,model_constraints={**context.model_constraints,"nonnegative":True})
    return context


def prepare(context,parent):
    if parent.get("algorithm")!=A:
        return context,None
    f=context.sources[0].dataset.get(context.variable)
    if (context.model_constraints.get("nonnegative") is not True or f is None
            or f.attrs.get("physical_variable","").strip().casefold() not in _MASS_QUANTITIES
            or UnitEngine.parse(f.attrs.get("units")).dimensionality!=UnitEngine.parse("ug/m3").dimensionality):
        raise SchemaError("Pressure clipping requires an explicitly nonnegative physical particulate mass concentration, never signed fields")
    local,proof=pressure_median.prepare(context,parent)
    source=local.sources[0].dataset
    # Projection cannot choose another horizontal target. Where the task
    # gave none, use these exact native axes, never a guessed raster.
    local=replace(local,target_lat=tuple(source.lat.values),target_lon=tuple(source.lon.values))
    f=source[context.variable]
    if not (f.values<0).any():
        p=proof[0]
        reason="The actual selected model pressure already meets the explicitly authorized nonnegative bound; no new information"
        raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
            no_operation=dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,reason=reason,
                              reason_code="EXACT_NONNEGATIVE_MODEL_PRESSURE",retained_values=int(f.size),
                              pressure=float(p.item()),pressure_unit=p.attrs["units"],preserved_source_index=0)))
    return local,proof


def finish(context,result,proof):
    p,t,bounds,removed=proof
    ds=result.data.dataset
    source=context.sources[0]
    data=source.dataset
    f=data[context.variable]
    final=ds[context.variable]
    if (final.dims!=("lat","lon") or not np.array_equal(final.lat,f.lat) or not np.array_equal(final.lon,f.lon)
            or "time" not in final.coords or not final.time.identical(t)
            or bounds and (bounds not in ds or not ds[bounds].identical(data[bounds]))
            or not np.array_equal(final.values,np.maximum(f.values,0))):
        raise SchemaError("Pressure clipping must preserve the actual horizontal/UTC plane and apply only its approved bound")
    ds=ds.assign_coords({p.name:p})
    attrs=dict(spatial_semantics="grid_estimate", source_role="model_estimate",
         ecodata_resource_provenance="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
         spatial_support_basis="nonnegative modeled particulate concentrations at actual pressure-plane centres")
    ds.attrs.update(attrs,algorithm_id=B);ds[context.variable].attrs.update(attrs)
    report={**result.report,"selected_pressure":dict(coordinate=p.name,value=float(p.item()),unit=p.attrs["units"]),
            "training":False,"measured_values_modified":False,"removed_unpropagated_fields":removed}
    record=TransformRecord(B,report,int(f.size),int(final.size))
    return replace(result,data=replace(source,dataset=ds,history=source.history+(record,)),report=report)
