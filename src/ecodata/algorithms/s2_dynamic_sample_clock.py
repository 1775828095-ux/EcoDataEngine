"""Native S2 blue optical dynamic fit may average only actually shared UTC samples."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

import numpy as np
import xarray as xr
import pandas as pd

from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import MEASURED
from .galileo_s2_radiometry import official_s2_band_scale

BLUE = "sentinel2_blue_surface_reflectance"
TOA = "sentinel2_blue_top_of_atmosphere_reflectance"
TOA_ROLE = "independent_original_cross_instrument_toa_pixel_centres"
_ENCODING = ("physical_variable", "radiometry_collection", "processing_level",
             "radiometry_representation", "toa_dn_scale", "toa_dn_offset")
_TOA_MARKERS = ("radiometry_collection", "processing_level", "radiometry_representation",
                "toa_dn_scale", "toa_dn_offset", "toa_calibration_measurement_kind")


@dataclass(frozen=True)
class OpticalCalibrationClock:
    native_utc: tuple
    physical_variable: str
    measured_source_fingerprint: str

    @property
    def toa(self):
        return self.physical_variable == TOA


def _known_toa_metadata(*metadatas):
    for meta in metadatas:
        if (meta.get("physical_variable")==TOA
                or meta.get("radiometry_collection")=="COPERNICUS/S2_HARMONIZED"
                or meta.get("processing_level")=="L1C"
                or meta.get("radiometry_representation") in {"toa_reflectance_fraction", "harmonized_toa_dn"}
                or meta.get("toa_calibration_measurement_kind") is not None):
            return True
    return False


def _toa_contract(bundle,field,observations):
    ds=bundle.dataset
    for attrs in (ds.attrs,field.attrs):
        if attrs.get("source_role",ds.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}:
            raise ValueError("Dynamic L1C TOA background must remain a separately identified original modeled TOA field")
    original_variables={field.name}
    for ax in ("lat","lon"):
        name=ds[ax].attrs.get("bounds") or ds[ax].encoding.get("bounds")
        if name:
            original_variables.add(name)
    if (bundle.history or set(ds.data_vars)-original_variables
            or any(field.attrs.get(k) for k in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
        raise ValueError("Dynamic L1C TOA needs the actual original modeled band, not derived or ambiguous calibration data")
    if any(k in ds.attrs and ds.attrs[k]!=field.attrs.get(k) for k in _ENCODING):
        raise ValueError("Dynamic L1C TOA dataset and band declare different radiometric domains or encoding")
    mode,_=official_s2_band_scale(field,"B2")
    if mode!="toa_reflectance_fraction" or field.attrs.get("units")!="1":
        raise ValueError("Dynamic L1C TOA requires physical reflectance fractions in unit 1 before fitting; convert encoded DNs explicitly")
    if (observations.attrs.get("toa_calibration_measurement_kind")!=TOA_ROLE
            or not isinstance(observations.attrs.get("toa_measurement_physical_definition"),str)
            or not observations.attrs["toa_measurement_physical_definition"].strip()
            or set(("height","z","pressure","altitude","elevation_unit","pressure_unit")) & set(observations)
            or any(observations.attrs.get(k)!=field.attrs.get(k) for k in _ENCODING)):
        raise ValueError("Dynamic L1C TOA requires an independently identified original same-band harmonized TOA pixel measurement, not surface or modeled estimates")
    if any(key in observations and not observations[key].eq(observations.attrs.get(key)).all()
           for key in (*_TOA_MARKERS,"physical_variable","source_id")):
        raise ValueError("Dynamic L1C TOA observation rows must agree with the original typed measured-source encoding")
    if ("source_role" in observations and not observations.source_role.astype(str).str.strip().str.casefold().isin(MEASURED).all()):
        raise ValueError("Dynamic L1C TOA rows must be original measured optical calibration, never modeled or protected")
    # Also apply Galileo's exact original encoding/float/CF rules to the measured scale.
    measured=xr.DataArray(observations.value.to_numpy(),dims="instrument",attrs={
        **observations.attrs,"units":"1"})
    original_mode,_=official_s2_band_scale(measured,"B2")
    if original_mode!="toa_reflectance_fraction":
        raise ValueError("Dynamic L1C TOA measured sample means must be true reflectance fractions")
    for axis, column, limit in (("lat","latitude",90),("lon","longitude",180)):
        coords=ds[axis].values
        if (coords.ndim!=1 or len(coords)<2 or coords.dtype.kind not in "fiu"
                or not np.isfinite(coords).all() or max(abs(coords))>limit or not np.all(np.diff(coords)>0)
                or not observations[column].between(coords[0],coords[-1]).all()):
            raise ValueError("Dynamic L1C TOA original measured positions must lie inside the actual modeled WGS84 footprint")


def scope(context):
    if len(context.sources)!=1 or context.variable!="B2":
        return None
    bundle=context.sources[0]
    ds=bundle.dataset
    f=ds.get(context.variable)
    if f is None:
        return None
    o=context.observations
    evidence=o.attrs if isinstance(o,pd.DataFrame) else {}
    physical=f.attrs.get("physical_variable")
    is_toa=_known_toa_metadata(ds.attrs,f.attrs,evidence) or (
        isinstance(o,pd.DataFrame) and "variable" in o and o.variable.eq(TOA).any())
    if not is_toa and physical!=BLUE:
        return None
    if is_toa and physical!=TOA:
        raise ValueError("Dynamic S2 surface and L1C TOA are different physical domains; do not re-label one as the other")
    if (f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims) or f.size>180_000
            or f.attrs.get("units")!="1" or f.attrs.get("temporal_semantics")!="instantaneous"
            or not f.attrs.get("physical_definition") or ds.attrs.get("crs")!="EPSG:4326"
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or f.time.dtype.kind!="M" or not _utc_declared(ds,f) or _protected(ds.attrs,f.attrs)
            or any(n in ds for n in ("time_bounds","time_bnds"))
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or not np.isfinite(f).all() or np.any((f<0.)|(f>1.))
            or not isinstance(o,pd.DataFrame) or not 12<=len(o)<=250 or not _identity(ds) or not _identity(o)
            or _identity(ds)==_identity(o) or _protected(o.attrs)
            or o.attrs.get("time_basis","").upper()!="UTC" or o.attrs.get("crs")!="EPSG:4326"
            or o.attrs.get("source_role") not in MEASURED or o.attrs.get("calibration_scope")!="development_only"
            or o.attrs.get("temporal_semantics")!="sample_mean_at_declared_utc_instants"
            or not {"latitude","longitude","value","time","variable","unit","station_id","split","qc_flag",
                    "period_start","period_end","contributing_sample_count"}<=set(o)
            or not o.split.eq("train").all() or not o.qc_flag.eq("VALID").all()
            or any(o[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in o)
            or o.station_id.isna().any() or not o.station_id.astype(str).str.strip().ne("").all()
            or not o.station_id.astype(str).str.strip().str.casefold().is_unique
            or o.duplicated(["latitude","longitude"]).any()
            or not np.isfinite(o[["value","latitude","longitude"]].to_numpy(float)).all()
            or not o.value.between(0.,1.).all() or not o.unit.eq("1").all() or not o.variable.eq(physical).all()):
        raise ValueError("Dynamic S2 optical calibration requires genuine native UTC reflectance and independent train-only measured same-band sample means")
    if is_toa:
        _toa_contract(bundle,f,o)
    clock=pd.DatetimeIndex(f.time.values)
    raw=o.attrs.get("sample_times_utc")
    if not isinstance(raw,(list,tuple)) or not all(isinstance(t,str) and ":" in t and len(t)>12 for t in raw):
        raise ValueError("Dynamic S2 calibration needs all actual sample mean source UTC labels")
    declared=pd.DatetimeIndex(pd.to_datetime(list(raw),utc=True,errors="coerce",format="mixed")).tz_localize(None)
    def column(name):
        if (pd.api.types.is_numeric_dtype(o[name]) or (is_toa and not o[name].map(
                lambda stamp: isinstance(stamp,(datetime,np.datetime64)) or (
                    isinstance(stamp,str) and ":" in stamp and len(stamp)>12)).all())):
            raise ValueError("Dynamic S2 calibration needs dated original observation clock labels; no numeric time offsets")
        return pd.DatetimeIndex(pd.to_datetime(o[name],utc=True,errors="coerce",format="mixed")).tz_localize(None)
    start,stop,representative=(column(name) for name in ("period_start","period_end","time"))
    if (not 3<=len(clock)<=24 or clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing
            or clock[-1]-clock[0]>pd.Timedelta(hours=12)
            or declared.hasnans or not np.array_equal(declared.values,clock.values)
            or any(a.hasnans for a in (start,stop,representative))
            or not ((start==clock[0]).all() and (stop==clock[-1]).all() and representative.isin(clock).all())
            or not o.contributing_sample_count.eq(len(clock)).all()):
        raise ValueError("Dynamic S2 sample means must refer to exactly the same actual model UTC instants, not a shifted or substitute observation window")
    return OpticalCalibrationClock(tuple(str(t) for t in clock.values),physical,sha256(_identity(o).encode()).hexdigest())


def verify_output(values, optical):
    if not np.isfinite(values).all() or np.any((values<0.)|(values>1.)):
        label="harmonized L1C TOA" if optical.toa else "surface"
        raise ValueError(f"Dynamic S2 produced invalid physical {label} reflectance; no automatic clipping")
