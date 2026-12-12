"""Match the official NASA Harvest S2_HARMONIZED input encoding, not by guess.

The pinned Earth Engine extractor takes the Level-1C harmonized TOA collection
unchanged. Its normalized feature statistics are in the harmonized DN scale,
not surface reflectance, Sentinel-2 pre-offset DNs, or per-band z scores.
"""
import numpy as np

from ecodata.core.exceptions import SchemaError

COLLECTION="COPERNICUS/S2_HARMONIZED"
SCALE=1e-4
OPTICAL={"B2":"blue","B3":"green","B4":"red"}


def _number(value):
    return isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_)) and np.isfinite(value)


def official_s2_band_scale(band,name):
    """Require independent per-band evidence and refuse any unproved correction."""
    colour=OPTICAL[name]
    attrs=band.attrs
    mode=attrs.get("radiometry_representation")
    label=f"Galileo {name} needs explicit harmonized Sentinel-2 L1C TOA radiometry"
    if (attrs.get("physical_variable")!=f"sentinel2_{colour}_top_of_atmosphere_reflectance"
            or attrs.get("radiometry_collection")!=COLLECTION
            or attrs.get("processing_level")!="L1C"
            or not _number(attrs.get("toa_dn_scale"))
            or not np.isclose(attrs["toa_dn_scale"],SCALE,atol=1e-10,rtol=0)
            or not _number(attrs.get("toa_dn_offset"))
            or attrs["toa_dn_offset"]!=0
            or mode not in {"toa_reflectance_fraction","harmonized_toa_dn"} or band.dtype.kind not in "fiu"
            or not np.isfinite(band).all()):
        raise SchemaError(label + "; surface reflectance, unharmonized offsets and unknown encoding are not TOA DN")
    units=attrs.get("units")
    factor=1./SCALE if mode=="toa_reflectance_fraction" else 1.
    if (units not in ({"1","dimensionless"} if factor!=1. else {"DN"})
            or not band.size or float(band.min())<0. or float(band.max())>(1. if factor!=1. else 10_000.)):
        raise SchemaError(label + "; declared fraction or DN is outside the verified supported scale")
    # A CF-decoded file must not claim the still-encoded DN representation.
    encoded_scale=band.encoding.get("scale_factor")
    if ((encoded_scale is not None and (factor==1. or not _number(encoded_scale)
                                          or not np.isclose(encoded_scale,SCALE,atol=1e-10,rtol=0)))
            or band.encoding.get("add_offset",0) not in (None,0)
            or "scale_factor" in attrs or "add_offset" in attrs):
        raise SchemaError(label + "; inconsistent or unapplied CF scale/offset")
    return mode,factor


def official_s2_scales(group):
    return {name:official_s2_band_scale(group[name],name) for name in OPTICAL}
