"""Physical controls must never reinterpret a learned component as a measurement."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.bridges import UnitHarmonizeBridge
from ecodata.algorithms.composable_plugins import RobustSpikeMaskPlugin
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.galileo import GalileoFeaturePlugin
from ecodata.core.schemas import EcoDataBundle
from test_batch052_galileo_typed_geometry_and_units import tokens

def test_MAD_does_not_put_latent_components_on_one_physical_scale():
    b=tokens();c=AlgorithmContext((b,),"galileo_embedding","continuous",parameters=dict(clip_mode="median"))
    p=RobustSpikeMaskPlugin()
    assert "learned Nano" in str(p.compatibility(c).reasons)
    assert "learned Nano" in str(p.compatibility(replace(c,sources=(EcoDataBundle(b.dataset),))).reasons)
    d=xr.Dataset({"t":(("lat","lon"),[[282.,281.,283.],[3290.,283.,284.],[281.,282.,283.]],dict(units="K"))})
    physical=replace(c,variable="t",sources=(EcoDataBundle(d),))
    out=p.run(physical).data.dataset
    assert out.t.values[1,0]==283. and out.t.values[0,0]==282.


def test_correct_SRTM_slope_degrees_vs_raw_radians_with_real_conversion():
    z=xr.Dataset({"elevation":(("lat","lon"),[[120.,124.],[130.,135.]],dict(units="m")),
                  "slope":(("lat","lon"),[[.1,.3],[.5,.9]],dict(units="radian"))},
                  coords=dict(lat=[30.,31.],lon=[110.,111.]),attrs=dict(crs="EPSG:4326"))
    c=AlgorithmContext((EcoDataBundle(z),),"galileo_embedding","continuous")
    p=GalileoFeaturePlugin()
    assert any("metres and slope in degrees" in reason for reason in p.compatibility(c).reasons)
    fixed=UnitHarmonizeBridge().run(replace(c,variable="slope",parameters={"target_unit":"degree"})).data
    np.testing.assert_allclose(fixed.dataset.slope,np.rad2deg(z.slope))
    assert not any("metres and slope in degrees" in reason for reason in p.compatibility(replace(c,sources=(fixed,))).reasons)
