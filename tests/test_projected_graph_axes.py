"""A registered CRS bridge publishes linear axes before file export."""
from dataclasses import replace
from io import BytesIO

import numpy as np
from pyproj import Transformer
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as


@pytest.mark.parametrize("crs,lats,lons,native_unit",[
    ("EPSG:32613",[31.2,31.3,31.4,31.5],[-104.9,-104.8,-104.7,-104.6],"m"),
    ("EPSG:2227",[37.,37.1,37.2,37.3],[-121.8,-121.7,-121.6,-121.5],"US survey foot")
])
def test_projected_graph_has_true_native_xy_axes_and_preserves_actual_values(crs,lats,lons,native_unit):
    stamp=np.datetime64("2024-03-14T09:00")
    raw=xr.Dataset({"v":(("lat","lon"),280+np.arange(16).reshape((4,4))*.1,
                    dict(units="K",data_kind="continuous",spatial_semantics="point_estimate"))},
           coords=dict(lat=lats,lon=lons,time=xr.DataArray(stamp,attrs={"timezone":"UTC"})),
           attrs=dict(crs="EPSG:4326",spatial_x="lon",spatial_y="lat",time_basis="UTC"))
    c=AlgorithmContext((EcoDataBundle(raw),),"v","continuous",parameters={"target_crs":crs})
    reg=platform_registry()
    pipe=UnifiedAlgorithmPipeline(reg)
    result=pipe.compose(c,[("bridge.reproject_crs",{"resampling":"nearest"})],auto_bridge=False)
    out=result.data.dataset
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert out.v.dims==("y","x") and set(out.coords)=={"x","y","time"}
    assert out.x.attrs=={"units":native_unit,"standard_name":"projection_x_coordinate"}
    assert out.y.attrs=={"units":native_unit,"standard_name":"projection_y_coordinate"}
    assert out.attrs["spatial_x"]=="x" and out.attrs["spatial_y"]=="y"
    assert out.time.values==stamp and out.time.attrs["timezone"]=="UTC"
    assert out.v.attrs["spatial_semantics"]=="point_estimate"
    longitude,latitude=Transformer.from_crs(crs,"EPSG:4326",always_xy=True).transform(*np.meshgrid(out.x,out.y))
    y=np.abs(latitude[:,:,None]-np.asarray(lats)).argmin(axis=-1)
    x=np.abs(longitude[:,:,None]-np.asarray(lons)).argmin(axis=-1)
    np.testing.assert_allclose(out.v.values[np.isfinite(out.v)],raw.v.values[y,x][np.isfinite(out.v)])
    assert np.isfinite(out.v).sum()>=9
    # A geographic-only algorithm cannot treat projected metres or feet as degrees.
    rejection=reg.get("spatial.regrid.bilinear").compatibility(
         replace(c,sources=(EcoDataBundle(out),),target_lat=tuple(lats),target_lon=tuple(lons)))
    assert not rejection.eligible and "rectilinear lat and lon dimensions" in str(rejection.reasons)
    back=reg.get("bridge.reproject_crs").run(replace(c,sources=(EcoDataBundle(out),),parameters=
                                           {"target_crs":"EPSG:4326","resampling":"nearest"})).data.dataset
    assert back.v.dims==("lat","lon") and back.lat.attrs["units"]=="degrees_north"
    payload,_,_=export_dataset_as(out,"projected","NetCDF","v")
    with xr.open_dataset(BytesIO(payload)) as restored:
        xr.testing.assert_equal(restored,out)
        assert restored.x.attrs["units"]==native_unit
