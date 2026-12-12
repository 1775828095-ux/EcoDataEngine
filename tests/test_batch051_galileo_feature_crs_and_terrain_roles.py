"""Structural guard regressions; official Nano runtime checked separately."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.galileo import GalileoFeaturePlugin
from ecodata.algorithms.bridges import CRSReprojectBridge
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.desktop.pair_processing import artifact

G="features.galileo_nano"
V="galileo_embedding"


def test_new_crs_is_actual_full_feature_warp_never_renames_axes_or_promotes_terrain_value():
    y=4183257.+np.arange(4)*60.;x=468444.+np.arange(4)*60.
    j,k,h=np.indices((4,4,128))
    v=(.1+.071*j+.045*k+.0098*j*k+.0025*h*np.sin(.43*k+.7*j)).astype("f")
    d=xr.Dataset({V:(("feature_y","feature_x","embedding"),v,dict(units="1"))},
        coords=dict(feature_y=np.arange(4),feature_x=np.arange(4),embedding=np.arange(128),
                    y=("feature_y",y,dict(units="m")),x=("feature_x",x,dict(units="m"))),
        attrs=dict(algorithm=G,processing_stage="feature_extraction",crs="EPSG:32610",reference_group="SRTM"))
    rec=TransformRecord(G,dict(groups=["SRTM"],patch_size=2,input_resolution_m=30),64,16,0.)
    pr=Transformer.from_crs("EPSG:32610","EPSG:3857",always_xy=True)
    px,py=pr.transform(float(np.mean(x))+4.2,float(np.mean(y))-11.9)
    g=xr.Dataset(coords=dict(x=("x",px+np.array([-58.,0.,58.]),dict(units="m")),
             y=("y",py+np.array([-61.,0.,61.]),dict(units="m"))),attrs=dict(crs="EPSG:3857"))
    c=AlgorithmContext((EcoDataBundle(d,(rec,)),),V,"continuous",
        parameters=dict(target_grid=g,target_crs="EPSG:3857",resampling="bilinear"))
    b=CRSReprojectBridge()
    z=b.run(c).data.dataset
    xx,yy=np.meshgrid(g.x.values,g.y.values)
    backward=Transformer.from_crs("EPSG:3857","EPSG:32610",always_xy=True)
    x1,y1=backward.transform(xx,yy)
    expected=RegularGridInterpolator((y,x),v)(np.c_[y1.ravel(),x1.ravel()]).reshape(3,3,128)
    np.testing.assert_allclose(z[V],expected,atol=1e-6,rtol=0)
    assert z[V].attrs["source_role"]=="learned_feature" and z[V].attrs["not_native_encoder_output"]=="true"
    f,_=artifact(z,"reprojected-features-not-data.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as nc:
        for label in ("x","y",V,"embedding"):
            np.testing.assert_array_equal(nc[label],z[label])
    outside=g.assign_coords(x=("x",g.x.values+300.,dict(units="m")))
    assert "cannot extrapolate" in str(b.compatibility(replace(c,parameters={**c.parameters,"target_grid":outside})).reasons)
    assert not b.compatibility(replace(c,sources=(EcoDataBundle(d),))).eligible


@pytest.mark.parametrize("statistic",["min","median","max"])
def test_galileo_rejects_explicit_terrain_area_statistic_not_native_elevation(statistic):
    d=xr.Dataset({"elevation":(("y","x"),np.array([[140.,141.],[142.,143.]]),dict(units="m")),
                  "slope":(("y","x"),np.array([[.4,.6],[.7,.5]]),dict(units="degree"))},
                 coords=dict(y=[1500.,1530.],x=[700.,730.]),attrs=dict(crs="EPSG:32610"))
    c=AlgorithmContext((EcoDataBundle(d),),V,"continuous")
    p=GalileoFeaturePlugin()
    assert all("not a verified SRTM elevation" not in repr(t) for t in p.compatibility(c).reasons)
    w=d.copy(deep=True);w.elevation.attrs.update(spatial_semantics="cell_"+statistic,spatial_statistic=statistic)
    assert "not a verified SRTM elevation" in str(p.compatibility(replace(c,sources=(EcoDataBundle(w),))).reasons)
