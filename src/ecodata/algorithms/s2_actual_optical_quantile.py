"""True earlier-only blue-band fits, keeping L2A and harmonized L1C domains distinct."""
import numpy as np

from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import MEASURED

BLUE="sentinel2_blue_surface_reflectance"
TOA_BLUE="sentinel2_blue_top_of_atmosphere_reflectance"
TOA_PROFILE="native_harmonized_l1c_toa"
TOA_METHODS=frozenset({"eqm","qdm","dqm","scaling"})


def scope(context, reference, history, current, method):
    if method not in TOA_METHODS or context.variable!="B2":
        return False
    from .galileo_s2_radiometry import COLLECTION, official_s2_band_scale
    from ecodata.core.exceptions import SchemaError

    arrays=(reference,history,current)
    phys=current.attrs.get("physical_variable")
    typed_toa=any(a.attrs.get("physical_variable")==TOA_BLUE or a.attrs.get("processing_level")=="L1C"
                  or a.attrs.get("radiometry_collection")==COLLECTION
                  or a.attrs.get("radiometry_representation") in {"toa_reflectance_fraction","harmonized_toa_dn"} for a in arrays)
    if not typed_toa and (method in {"eqm","scaling"} or phys!=BLUE):
        # No new gate for legitimate L2A/nonoptical EQM or Scaling; the new branch
        # exists only for declared harmonized L1C TOA.
        return False
    native=context.sources[0].dataset
    if typed_toa:
        for a in arrays:
            if a.dims!=("time","lat","lon") or a.size>2_000_000:
                raise ValueError("Harmonized L1C B2 fitting requires a bounded original time/latitude/longitude tile")
            try:
                representation,_=official_s2_band_scale(a,"B2")
            except SchemaError as error:
                raise ValueError("S2 quantile fitting needs same-band harmonized L1C TOA: "+str(error)) from error
            if (representation!="toa_reflectance_fraction" or a.attrs.get("units")!="1"
                    or a.attrs.get("crs",native.attrs.get("crs") if a is current else None)!=native.attrs.get("crs")):
                raise ValueError("Harmonized L1C B2 fitting requires true decoded TOA fractions in 1 on the same approved CRS; DN is only accepted at the encoder boundary")
    kind=current.attrs.get("spatial_semantics")
    good_roles={"simulation","historical_simulation","model","model_estimate","forecast"}
    common=(kind in {"grid_estimate","point_estimate"} and native.attrs.get("crs")=="EPSG:4326"
        and _identity(native) and _identity(history)==_identity(native)
        and _identity(reference) and _identity(reference)!=_identity(native)
        and native.attrs.get("source_role") in good_roles
        and history.attrs.get("source_role") in good_roles and reference.attrs.get("source_role") in MEASURED
        and not _protected(native.attrs,current.attrs,reference.attrs,history.attrs)
        and not {"time_bounds","time_bnds"}&set(native.variables))
    if not common:
        raise ValueError("Same-band S2 optical quantile fitting needs independent earlier measured and archived same-model source identities")
    axes=[]
    for a in arrays:
        if (a.dims!=("time","lat","lon") or set(a.coords)!=set(a.dims) or a.size>2_000_000
                or not all(np.array_equal(a[k],current[k]) for k in ("lat","lon"))
                or a.attrs.get("physical_variable")!=(TOA_BLUE if typed_toa else BLUE) or a.attrs.get("units")!="1"
                or a.attrs.get("physical_definition")!=current.attrs.get("physical_definition")
                or not a.attrs.get("physical_definition") or a.attrs.get("spatial_semantics")!=kind
                or a.attrs.get("temporal_semantics")!="instantaneous"
                or a.time.dtype.kind!="M" or a.time.attrs.get("bounds") or a.time.encoding.get("bounds")
                or not _utc_declared(native if a is current else a,a)
                or not np.isfinite(a).all() or np.any((a.values<0.)|(a.values>1.))):
            raise ValueError("Same-band S2 calibration requires real wavelength-compatible bounded reflectance on the same instantaneous spatial and UTC support")
        ticks=a.time.values
        if len(ticks)<2 or np.isnat(ticks).any() or not np.all(np.diff(ticks)>np.timedelta64(0,"ns")):
            raise ValueError("Same-band S2 calibration needs ordered distinct genuine UTC times")
        axes.append(ticks.astype("datetime64[ns]"))
    obs,model,now=axes
    if not np.array_equal(obs,model) or max(obs[-1],model[-1])>=now[0]:
        raise ValueError("S2 optical quantile calibration must end strictly before the native application")
    old_step=np.diff(model)
    new_step=np.diff(now)
    if not (np.all(old_step==old_step[0]) and np.all(new_step==old_step[0]) and
            (now[0]-model[0])%old_step[0]==np.timedelta64(0,"ns")):
        raise ValueError("S2 optical quantile fitting needs the same actual UTC cadence and phase, not shifted reflectance")
    return TOA_PROFILE if typed_toa else True


def checked_output(array):
    if not np.isfinite(array).all() or np.any((array.values<0.)|(array.values>1.)):
        raise ValueError("S2 optical quantile result is not bounded physical reflectance; no automatic clipping or relabeling")
