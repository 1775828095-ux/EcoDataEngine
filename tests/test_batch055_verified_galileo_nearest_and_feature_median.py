"""Structural controls; actual official weights run in separate strict CPU evidence."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch052_galileo_typed_geometry_and_units import tokens,V


@pytest.mark.parametrize("op",["spatial.regrid.nearest","spatial.median_filter"])
def test_feature_transform_is_precisely_typed_numeric_not_observed(op):
    obj=tokens();d=obj.dataset;source=d[V].values
    y,x=d.y.values,d.x.values
    q=d.copy(deep=True);q[V].values[1,1,:]+=.29;obj=replace(obj,dataset=q);source=q[V].values
    if op=="spatial.regrid.nearest":
        y=y[:3]+[10.,42.,22.];x=x[:3]+[21.,39.,48.]
        yy,xx=np.meshgrid(y,x,indexing="ij")
        expected=RegularGridInterpolator((q.y.values,q.x.values),source,method="nearest")(
                 np.c_[yy.ravel(),xx.ravel()]).reshape(3,3,128)
    else:
        stencils=np.lib.stride_tricks.sliding_window_view(
            np.pad(source,((1,1),(1,1),(0,0)),mode="symmetric"),(3,3),axis=(0,1))
        expected=np.median(stencils,axis=(-2,-1))
    target=xr.Dataset(coords=dict(y=("y",y,dict(units="m")),x=("x",x,dict(units="m"))),attrs=dict(crs="EPSG:32610"))
    c=AlgorithmContext((obj,),V,"continuous",parameters=dict(target_grid=target))
    plug=platform_registry().get(op)
    result=plug.run(c).data.dataset
    np.testing.assert_array_equal(result[V],expected)
    assert result[V].attrs["source_role"]=="learned_feature"
    assert result[V].attrs["not_an_observation_or_areal_statistic"]=="true"
    with xr.open_dataset(BytesIO(artifact(result,"actual_nonphysical_feature_output.nc",V)[0][1])) as nc:
        xr.testing.assert_equal(nc[V],result[V])
    changed=target.assign_coords(x=("x",x+300.,dict(units="m")))
    for bad in (changed,target.assign_attrs(crs="EPSG:4326"),target.assign_attrs(split="holdout"),target.assign(elevation=("x",x))):
        assert not plug.compatibility(replace(c,parameters={"target_grid":bad})).eligible
    assert not plug.compatibility(replace(c,sources=(EcoDataBundle(q),))).eligible
