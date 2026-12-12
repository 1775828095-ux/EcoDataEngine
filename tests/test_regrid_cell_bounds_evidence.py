"""Changing cell labels must not retain dangling raw bounds metadata."""
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import GridRegridder, RegridConfig


def daily_footprint():
    t=pd.date_range("2024-02-28",periods=2)
    d=xr.Dataset(
        {"rain":(("time","lat","lon"),np.arange(32.,dtype=float).reshape(2,4,4),
                 {"units":"mm","data_kind":"continuous","spatial_semantics":"cell_mean"}),
         "lat_bounds":(("lat","bnds"),np.array([[31.,31.5],[31.5,32.],[32.,32.5],[32.5,33.]])),
         "lon_bounds":(("lon","bnds"),np.array([[-106.,-105.5],[-105.5,-105.],[-105.,-104.5],[-104.5,-104.]])),
         "time_bounds":(("time","bnds"),np.column_stack([t.values,(t+pd.Timedelta(days=1)).values]))},
        coords={"time":t,"lat":[31.25,31.75,32.25,32.75],"lon":[-105.75,-105.25,-104.75,-104.25]},
        attrs={"crs":"EPSG:4326"})
    for axis in ("lat","lon","time"):
        d[axis].attrs["bounds"]=f"{axis}_bounds"
    return d


def test_regridding_does_not_claim_raw_cell_bounds_on_different_target_cells():
    src=daily_footprint()
    result=GridRegridder(RegridConfig("conservative",(31.5,32.5),(-105.5,-104.5),"rain")).apply(EcoDataBundle(src)).data.dataset
    assert result.rain.shape == (2,2,2)
    assert all("bounds" not in result[name].attrs for name in ("lat","lon"))
    assert all(name not in result for name in ("lat_bounds","lon_bounds"))
    xr.testing.assert_identical(result.time_bounds,src.time_bounds)


def test_unchanged_axis_coordinates_retain_their_actual_cell_bounds():
    src=daily_footprint()
    result=GridRegridder(RegridConfig("nearest",tuple(src.lat.values),tuple(src.lon.values),"rain")).apply(EcoDataBundle(src)).data.dataset
    for axis in ("lat","lon"):
        assert result[axis].attrs["bounds"] == f"{axis}_bounds"
        xr.testing.assert_identical(result[axis+"_bounds"],src[axis+"_bounds"])
    xr.testing.assert_identical(result.time_bounds,src.time_bounds)
