"""Independently verified optional weights are covered by the exact CPU witness."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.galileo import GalileoFeaturePlugin
from ecodata.algorithms.galileo_s2_radiometry import OPTICAL,COLLECTION,official_s2_scales
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle


def scene():
    y,x=np.indices((4,4))
    z=xr.Dataset(coords=dict(lat=37.8+np.arange(4)*.00027,lon=-123.33+np.arange(4)*.00034),
                 attrs=dict(crs="EPSG:4326"))
    for i,(b,h) in enumerate(OPTICAL.items()):
        z[b]=(("lat","lon"),(.125+.017*y+.013*x+.108*i),dict(
              units="1",physical_variable=f"sentinel2_{h}_top_of_atmosphere_reflectance",
              radiometry_collection=COLLECTION,processing_level="L1C",radiometry_representation="toa_reflectance_fraction",
              toa_dn_scale=.0001,toa_dn_offset=0))
    return z


def test_true_TOA_fraction_versus_harmonized_original_DN_scales_only_corresponding_channel():
    d=scene()
    d.B3.values[:]*=10_000.
    d.B3.attrs.update(units="DN",radiometry_representation="harmonized_toa_dn")
    d.B2.encoding.update(scale_factor=np.float32(.0001),add_offset=0.)
    assert official_s2_scales(d)=={"B2":("toa_reflectance_fraction",10000.),
                                  "B3":("harmonized_toa_dn",1.),"B4":("toa_reflectance_fraction",10000.)}
    assert not any("L1C TOA" in reason for reason in GalileoFeaturePlugin().compatibility(
        AlgorithmContext((EcoDataBundle(d),),"galileo_embedding","continuous")).reasons)


@pytest.mark.parametrize("change",[
    {"physical_variable":"sentinel2_blue_surface_reflectance"},
    {"radiometry_collection":"COPERNICUS/S2"},
    {"radiometry_collection":"COPERNICUS/S2_SR_HARMONIZED"},
    {"processing_level":"L2A"},{"radiometry_representation":"ambiguous"},
    {"radiometry_representation":"harmonized_toa_dn"},{"toa_dn_offset":-.1},
    {"toa_dn_scale":.01},{"units":"percent"},{"scale_factor":.0001},
])
def test_no_unharmonized_or_surface_or_unknown_toa_label_is_used(change):
    d=scene()
    d.B2.attrs.update(change)
    with pytest.raises(SchemaError,match="L1C TOA"):
        official_s2_scales(d)


@pytest.mark.parametrize("encoding",[dict(scale_factor=.01),dict(add_offset=-.1)])
def test_CFD_decoding_cannot_conflict_with_actual_model_input(encoding):
    d=scene();d.B2.encoding.update(**encoding)
    with pytest.raises(SchemaError,match="inconsistent"):
        official_s2_scales(d)
