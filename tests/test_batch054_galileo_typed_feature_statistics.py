"""Structural controls; actual Galileo Nano CPU weights tested separately."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RectBivariateSpline

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch052_galileo_typed_geometry_and_units import tokens,V

@pytest.mark.parametrize("mode",["cubic","median"])
def test_verified_cubic_or_median_is_only_a_nonphysical_feature_result(mode):
    bundle=tokens();ds=bundle.dataset
    y,x=ds.y.values,ds.x.values
    name="spatial.xarray_"+mode
    if mode=="cubic":
        qy=y[:-1]+[12.,19.,31.];qx=x[:-1]+[16.,33.,25.]
        gold=np.stack([RectBivariateSpline(y,x,ds[V].values[:,:,j])(qy,qx) for j in range(128)],axis=-1)
    else:
        qy=y.reshape(2,2).mean(axis=1);qx=x.reshape(2,2).mean(axis=1)
        gold=np.median(ds[V].values.reshape(2,2,2,2,128),axis=(1,3))
    tg=xr.Dataset(coords=dict(y=("y",qy,dict(units="m")),x=("x",qx,dict(units="m"))),
        attrs=dict(crs="EPSG:32610"))
    cc=AlgorithmContext((bundle,),V,"continuous",parameters={"target_grid":tg})
    plug=platform_registry().get(name)
    out=plug.run(cc).data.dataset
    np.testing.assert_allclose(out[V],gold,atol=5e-6 if mode=="cubic" else 1e-6,rtol=0)
    assert out[V].attrs["source_role"]=="learned_feature"
    assert out[V].attrs["not_an_observation_or_areal_statistic"]=="true"
    with xr.open_dataset(BytesIO(artifact(out,"typed-nonphysical-not-areal.nc",V)[0][1])) as nc:
        xr.testing.assert_equal(nc[V],out[V])
    shift=tg.assign_coords(x=("x",qx+300.,dict(units="m")))
    if mode=="cubic":
        wrong=tg.assign_coords(x=("x",x[:3],dict(units="m")),y=("y",y[:3],dict(units="m")))
        chopped=replace(bundle,dataset=ds.isel(feature_y=slice(None,-1)))
        assert not plug.compatibility(replace(cc,sources=(chopped,))).eligible
    else:wrong=tg.assign_coords(x=("x",qx+1.,dict(units="m")))
    for b in (shift,wrong,tg.assign_attrs(crs="EPSG:4326"),tg.assign(pm=("x",qx)),tg.assign_attrs(split="holdout")):
        assert not plug.compatibility(replace(cc,parameters={"target_grid":b})).eligible
    assert not plug.compatibility(replace(cc,sources=(EcoDataBundle(ds),))).eligible
