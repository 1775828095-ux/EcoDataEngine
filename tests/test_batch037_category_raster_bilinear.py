
"""Different geographic target centres retain the complete category composition."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_reconstruction_area_estimand import bounded


def test_057_native_fractions_to_safely_scoped_raster_bilinear():
    y = np.linspace(31.0, 32.2, 8)
    x = y - 136.
    raw = bounded(xr.Dataset(
        {"land_use": (("lat", "lon"), np.tile(np.repeat([1, 4, 7, 1], 2), (8, 1)).astype("int16"),
                      dict(units="1", data_kind="categorical", spatial_semantics="cell_category",
                           physical_variable="land_cover_class"))},
        coords=dict(lat=y, lon=x, time=xr.DataArray(np.datetime64("2024-02-01T00:00"),
                                                   attrs=dict(timezone="UTC", time_basis="UTC"))),
        attrs=dict(crs="EPSG:4326", source_id="verified-native-land-use", time_basis="UTC")))
    iy, ix = y.reshape(4, 2).mean(1), x.reshape(4, 2).mean(1)
    by, bx = tuple(np.linspace(iy[0]+.03, iy[-1]-.02, 5)), tuple(np.linspace(ix[0]+.041, ix[-1]-.026, 6))
    target = xr.Dataset(coords=dict(lat=iy,lon=ix), attrs=dict(crs="EPSG:4326"))
    c = AlgorithmContext((EcoDataBundle(raw),), "land_use", "categorical", by, bx,
                         parameters={"target_grid":target}, model_constraints={"unit":"1"})
    a = dict(id="a", algorithm="spatial.xarray_fractions", parents=["source:0"], parameters={})
    b = dict(id="b", algorithm="raster_task.spatial.bilinear", parents=["a"], parameters={})
    p = UnifiedAlgorithmPipeline(platform_registry())
    def run(c,*nodes):
        r=p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
        assert all(n["algorithm"] in [q["operation"] for q in r.report["trace"]] for n in nodes)
        return r.data.dataset
    parent=run(c,a)
    out=run(c,a,b)
    points=np.stack(np.meshgrid(by,bx,indexing="ij"),axis=-1)
    oracle=np.stack([RegularGridInterpolator((iy,ix),plane)(points) for plane in parent.land_use.values])
    np.testing.assert_allclose(out.land_use,oracle,rtol=0,atol=1e-10)
    np.testing.assert_allclose(out.land_use.sum("category"),1.,rtol=0,atol=1e-9)
    assert out.land_use.attrs["spatial_semantics"]=="category_fraction_estimate"
    assert out.land_use.attrs["areal_support_status"]=="unverified_centre_estimate"
    assert out.time.ndim==0 and out.time.values==raw.time.values and out.time.attrs["timezone"]=="UTC"
    moved=raw.copy(deep=True);moved.land_use.values[2,2]=7
    alt=run(replace(c,sources=(EcoDataBundle(moved),)),a,b)
    assert float(abs(alt.land_use-out.land_use).max())==pytest.approx(.1520530921231647,abs=1e-10)
    with pytest.raises(DAGError,match="inside the actual source centre coverage"):
        run(replace(c,target_lat=(iy[0]-.03,*by[1:])),a,b)
    corrupted=parent.copy(deep=True);corrupted.land_use.values[0,1,1]+=1.2
    with pytest.raises(DAGError,match="finite normalized composition"):
        run(replace(c,sources=(EcoDataBundle(corrupted),),semantic_type="continuous"),dict(b,parents=["source:0"]))
    payload,_=artifact(out,"verified-fraction-centres.nc","land_use")
    with xr.open_dataset(BytesIO(payload[1])) as back:
        xr.testing.assert_equal(out.land_use,back.land_use)
        assert back.land_use.attrs["areal_support_status"]=="unverified_centre_estimate"
