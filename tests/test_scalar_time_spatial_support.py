"""Preserve real scalar temporal bounds, never manufacture them from coordinates."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.unchanged_time_support import preserve_unchanged_time_support
from ecodata.core.schemas import EcoDataBundle

STAMP=np.datetime64("2024-02-29T10:00:00","ns")
PARAMS=dict(unit="K",output_unit="K")


def snapshot():
    ds=xr.Dataset({"temperature":(("lat","lon"),np.arange(16.).reshape(4,4)+280.,
         dict(units="K",physical_variable="air_temperature",spatial_semantics="point_estimate",
              temporal_semantics="interval_mean",data_kind="continuous"))},
        coords=dict(lat=[31.25,31.75,32.25,32.75],lon=[-105.75,-105.25,-104.75,-104.25],
                    time=xr.DataArray(STAMP,attrs={"timezone":"UTC","bounds":"time_bounds"})),
        attrs={"crs":"EPSG:4326","time_basis":"UTC"})
    ds["time_bounds"]=("bnds",np.asarray([STAMP,STAMP+np.timedelta64(1,"h")]))
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2024-02-29"
    return ds


def test_registered_spatial_mean_and_nearest_keep_the_exact_scalar_source_bounds():
    reg=platform_registry()
    src=snapshot()
    coarse=xr.Dataset(coords={"lat":[31.5,32.5],"lon":[-105.5,-104.5]},attrs={"crs":"EPSG:4326"})
    case=AlgorithmContext((EcoDataBundle(src),),"temperature","continuous",
                          (31.6,31.8,32.2,32.4),(-105.4,-105.2,-104.8,-104.6),
                          model_constraints=PARAMS,parameters={"target_grid":coarse})
    out=UnifiedAlgorithmPipeline(reg).compose(case,
             ["spatial.xarray_mean","raster_task.spatial.nearest"],auto_bridge=False).data.dataset
    assert out.time.values==STAMP and out.time.attrs["bounds"]=="time_bounds"
    xr.testing.assert_identical(out.time_bounds,src.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reopened:
        xr.testing.assert_equal(reopened.time_bounds,src.time_bounds)
    source_missing=src.drop_vars("time_bounds")
    missing=reg.get("spatial.xarray_mean").run(replace(case,sources=(EcoDataBundle(source_missing),))).data.dataset
    assert "time_bounds" not in missing and "bounds" not in missing.time.attrs


def test_changed_label_or_unknown_interval_do_not_inherit_bounds():
    src=snapshot()
    changed=xr.Dataset({"temperature":(("lat","lon"),np.zeros((2,2)))},
        coords={"lat":[31.5,32.5],"lon":[-105.5,-104.5],"time":STAMP+np.timedelta64(1,"h")})
    after=preserve_unchanged_time_support(src,changed)
    assert "time_bounds" not in after and after.time.values!=STAMP
    bad=src.copy(deep=True)
    bad.time_bounds.values[:]=[STAMP+np.timedelta64(1,"h"),STAMP+np.timedelta64(2,"h")]
    same=preserve_unchanged_time_support(bad,changed.assign_coords(time=STAMP))
    assert "time_bounds" not in same and "bounds" not in same.time.attrs
