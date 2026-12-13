"""Structural regression; the optional pinned encoder is tested separately."""
from datetime import datetime
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.desktop.pair_processing import artifact

V="galileo_embedding"
A="features.galileo_nano"


@pytest.mark.parametrize("method",["spatial.xarray_mean","spatial.xarray_max","spatial.nearest","spatial.regrid.bilinear"])
def test_verified_feature_geometry_works_on_all_channels_without_physical_retyping(method):
    y=4183105.+np.arange(4)*60;x=468450.+np.arange(4)*60
    d=np.arange(2048,dtype="float32").reshape(4,4,128)/2048-.39
    ds=xr.Dataset({V:(("feature_y","feature_x","embedding"),d,dict(units="1"))},
        coords=dict(feature_y=np.arange(4),feature_x=np.arange(4),embedding=np.arange(128),
            y=("feature_y",y,dict(units="m")),x=("feature_x",x,dict(units="m"))),
        attrs=dict(crs="EPSG:32610",processing_stage="feature_extraction",algorithm=A,reference_group="SRTM"))
    proof=TransformRecord(A,dict(groups=["SRTM"],patch_size=2,input_resolution_m=30),64,16,0.)
    src=EcoDataBundle(ds,(proof,))
    if method.startswith("spatial.xarray"):
        yy=y.reshape(2,2).mean(axis=1);xx=x.reshape(2,2).mean(axis=1)
        arranged=d.reshape(2,2,2,2,128)
        oracle=arranged.mean(axis=(1,3)) if method.endswith("mean") else arranged.max(axis=(1,3))
    else:
        yy=y[:-1]+[12.,21.,35.];xx=x[:-1]+[18.,38.,47.]
        if method=="spatial.nearest":
            oracle=d[np.abs(y[:,None]-yy[None,:]).argmin(axis=0)[:,None],
                     np.abs(x[:,None]-xx[None,:]).argmin(axis=0)[None,:]]
        else:oracle=ds[V].swap_dims({"feature_y":"y","feature_x":"x"}).interp(y=yy,x=xx).values
    grid=xr.Dataset(coords=dict(y=("y",yy,dict(units="m")),x=("x",xx,dict(units="m"))),
        attrs=dict(crs="EPSG:32610",source_id="bounded checked target geometry"))
    ctx=AlgorithmContext((src,),V,"continuous",parameters={"target_grid":grid})
    plug=platform_registry().get(method)
    check=plug.compatibility(ctx)
    assert check.eligible,check.reasons
    out=plug.run(ctx).data.dataset
    assert out[V].attrs["source_role"]=="learned_feature"
    assert out[V].attrs["not_native_encoder_output"]=="true"
    np.testing.assert_allclose(out[V],oracle,rtol=0,atol=1e-7)
    with xr.open_dataset(BytesIO(artifact(out,"typed-feature-derivation.nc",V)[0][1])) as nc:
        for key in (V,"x","y","embedding"):
            np.testing.assert_array_equal(nc[key],out[key])
    detached=replace(ctx,sources=(EcoDataBundle(ds),))
    assert not plug.compatibility(detached).eligible
    assert not plug.compatibility(replace(ctx,parameters={"target_grid":grid.assign_attrs(crs="EPSG:3857")})).eligible
    assert not plug.compatibility(replace(ctx,parameters={"target_grid":grid.assign_attrs(split="holdout")})).eligible
    fake=grid.assign({"unwanted":(("y","x"),np.full((len(yy),len(xx)),.44))})
    assert not plug.compatibility(replace(ctx,parameters={"target_grid":fake})).eligible
