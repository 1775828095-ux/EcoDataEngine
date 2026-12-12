"""Structural regressions; actual official model is exercised in a separate CPU gate."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from ecodata.algorithms.bridges import GridToPointsBridge,UnitHarmonizeBridge
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.desktop.pair_processing import artifact

V="galileo_embedding"
G="features.galileo_nano"


def tokens():
    x=468450.+np.arange(4)*60;y=4183105.+np.arange(4)*60
    j,k,h=np.indices((4,4,128))
    v=(.037*j-.011*k+.043*j*k+.003*h*np.cos(.4*j+.1*k)).astype("f")
    ds=xr.Dataset({V:(("feature_y","feature_x","embedding"),v,dict(units="1"))},
        coords=dict(feature_y=np.arange(4),feature_x=np.arange(4),embedding=np.arange(128),
            x=("feature_x",x,dict(units="m")),y=("feature_y",y,dict(units="m"))),
        attrs=dict(algorithm=G,processing_stage="feature_extraction",crs="EPSG:32610",reference_group="SRTM"))
    rec=TransformRecord(G,dict(groups=["SRTM"],patch_size=2,input_resolution_m=30),64,16,0.)
    return EcoDataBundle(ds,(rec,))


def test_feature_point_projection_keeps_all_coordinates_no_measurement_role():
    b=tokens();d=b.dataset
    x=d.x.values[:3]+[14.,38.,43.];y=d.y.values[:3]+[22.,41.,51.]
    pts=xr.Dataset(coords=dict(point=["a","b","c"],x=("point",x,dict(units="m")),y=("point",y,dict(units="m"))),
                   attrs=dict(crs="EPSG:32610"))
    c=AlgorithmContext((b,EcoDataBundle(pts)),V,"continuous",parameters=dict(method="linear"))
    plug=GridToPointsBridge()
    out=plug.run(c).data.dataset
    assert out[V].dims==("point","embedding")
    assert out[V].attrs["source_role"]=="learned_feature"
    assert out[V].attrs["not_an_observation_or_areal_statistic"]=="true"
    expected=RegularGridInterpolator((d.y.values,d.x.values),d[V].values)(np.c_[y,x])
    np.testing.assert_allclose(out[V],expected,atol=1e-6,rtol=0)
    with xr.open_dataset(BytesIO(artifact(out,"not-survey-observations.nc",V)[0][1])) as chk:
        xr.testing.assert_equal(out[V],chk[V])
    for bad in (pts.assign(elevation=("point",[1.7,2.0,1.9])),
                pts.assign_attrs(split="holdout"),pts.assign_attrs(crs="not a CRS"),pts.assign_attrs(crs="EPSG:4326"),
                pts.assign_coords(x=("point",x+500.,dict(units="m"))),
                pts.assign_coords(point=["a","a","c"])):
        assert not plug.compatibility(replace(c,sources=(b,EcoDataBundle(bad)))).eligible
    assert not plug.compatibility(replace(c,sources=(EcoDataBundle(d),c.sources[1]))).eligible


@pytest.mark.parametrize("identifier,mode",[("spatial.bilinear","linear"),("raster_task.spatial.nearest","nearest")])
def test_scoped_exact_feature_centre_operators_do_not_accept_physical_targets(identifier,mode):
    b=tokens();d=b.dataset;x=d.x.values[:3]+[12.,41.,47.];y=d.y.values[:3]+[17.,22.,45.]
    g=xr.Dataset(coords=dict(x=("x",x,dict(units="m")),y=("y",y,dict(units="m"))),attrs=dict(crs="EPSG:32610"))
    c=AlgorithmContext((b,),V,"continuous",parameters=dict(target_grid=g))
    plug=platform_registry().get(identifier)
    out=plug.run(c).data.dataset
    yy,xx=np.meshgrid(y,x,indexing="ij")
    expected=RegularGridInterpolator((d.y.values,d.x.values),d[V].values,method=mode)(
                                  np.c_[yy.ravel(),xx.ravel()]).reshape(out[V].shape)
    np.testing.assert_allclose(out[V],expected,rtol=0,atol=1e-7)
    assert out[V].attrs["source_role"]=="learned_feature"
    for bad in (g.assign(elevation=(("y","x"),np.ones((3,3)))),
                g.assign_attrs(crs="none"),g.assign_attrs(crs="EPSG:32609"),
                g.assign_coords(x=("x",x+600.,dict(units="m")))):
        assert not plug.compatibility(replace(c,parameters=dict(target_grid=bad))).eligible
    assert not plug.compatibility(replace(c,sources=(EcoDataBundle(d),))).eligible


def test_no_physical_percent_or_other_unit_for_learned_values():
    b=tokens();d=b.dataset;plug=UnitHarmonizeBridge()
    c=AlgorithmContext((b,),V,"continuous",parameters=dict(target_unit="1"))
    assert plug.no_operation(c)["executed"] is False
    for target in ("percent","m","K","dimensionless"):
        bad=replace(c,parameters=dict(target_unit=target))
        assert plug.no_operation(bad) is None and not plug.compatibility(bad).eligible
    for bad in (EcoDataBundle(d),replace(b,dataset=d.assign_attrs(split="holdout"))):
        cc=replace(c,sources=(bad,))
        assert plug.no_operation(cc) is None and not plug.compatibility(cc).eligible
    phys=xr.Dataset({"slope":(("lat","lon"),[[3.,4.],[5.,6.]],dict(units="degree"))},
                    coords=dict(lat=[30.,31.],lon=[110.,111.]))
    cp=replace(c,variable="slope",parameters=dict(target_unit="radian"),sources=(EcoDataBundle(phys),))
    np.testing.assert_allclose(plug.run(cp).data.dataset.slope,np.deg2rad(phys.slope))
