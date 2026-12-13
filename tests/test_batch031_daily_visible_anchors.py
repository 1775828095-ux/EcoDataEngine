"""Actual coarse daily amounts absent at an epoch do not become fake rainfall."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

V = "precipitation"
A = "fusion.visible_anchor_residual"
B = "reconstruction.daily_linear"


def inputs():
    time = pd.date_range("2025-02-12T12:00", periods=4, freq="D")
    def grid(id_, t, y, x, vals):
        d = xr.Dataset({V: (("time", "lat", "lon"), np.broadcast_to(np.array(vals)[:, None, None],
                      (len(vals), len(y), len(x))).copy(),
                      dict(units="mm", data_kind="continuous", physical_variable="precipitation_amount",
                           physical_definition="True 24-hour precipitation totals", spatial_semantics="grid_estimate",
                           temporal_semantics="accumulation", time_basis="UTC", source_role="model_estimate")),
                       "time_bounds": (("time", "bounds"), np.c_[(t-pd.Timedelta("1D")).values,t.values])},
                       coords=dict(time=t, lat=y, lon=x), attrs=dict(crs="EPSG:4326", source_id=id_, time_basis="UTC", source_role="model_estimate"))
        d.time.attrs.update(time_basis="UTC", bounds="time_bounds")
        d.time.encoding["units"] = d.time_bounds.encoding["units"] = "hours since 2025-01-01"
        return d
    fine = grid("original fine", time[[0,3]], [31.,31.3,31.6], [110.,110.3,110.6], [3.,5.])
    coarse = grid("separate original coarse", time, [30.9,31.7], [109.9,110.7], [2.,3.,np.nan,4.])
    c = AlgorithmContext((EcoDataBundle(fine), EcoDataBundle(coarse)), V, "continuous",
              target_lat=tuple(fine.lat.values), target_lon=tuple(fine.lon.values), parameters=dict(
              raster_target_times=list(map(str,time)),verified_station_target=dict(
                  entity_id="controlled-same-geometry",crs="EPSG:4326",lat=31.3,lon=110.3,source_id="verified site")))
    return fine,coarse,c


def nodes():
    return [dict(id="a",algorithm=A,parents=["source:0","source:1"],parameters=dict(fine_index=0,residual_strength=.4)),
            dict(id="site",algorithm="bridge.station_series",parents=["a"],parameters={"series_kind":"daily_precipitation"}),
            dict(id="b",algorithm=B,parents=["site"],parameters={})]


def test_visible_daily_model_keeps_absent_coarse_day_and_real_bounds_until_real_station_B():
    f,base,c=inputs()
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    actual=pipe.run_graph(c,dict(nodes=nodes()[:1],output="a"),allow_method_replanning=False).data.dataset
    assert actual[V].isel(time=2).isnull().all()
    assert actual.attrs["source_role"] == "model_estimate"
    np.testing.assert_array_equal(actual.time_bounds,base.time_bounds)
    graph=dict(nodes=nodes(),output="b")
    result=pipe.run_graph(c,graph,allow_method_replanning=False).data.dataset
    assert result[V].sel(time=base.time.values[2]).item() == pytest.approx(3.9)
    assert result[V+"__recovered"].sum().item() == 1
    assert result[V].attrs["source_role"] == "model_estimate"
    vary=f.copy(deep=True)
    vary[V].values[-1]+=0.6
    moved=pipe.run_graph(replace(c,sources=(EcoDataBundle(vary),c.sources[1])),graph,allow_method_replanning=False).data.dataset
    assert (moved[V]-result[V]).isel(time=2).item()==pytest.approx(.16)
    with xr.open_dataset(BytesIO(result.to_netcdf())) as back:
        np.testing.assert_array_equal(back.time_bounds,result.time_bounds)
        np.testing.assert_array_equal(back[V],result[V])


@pytest.mark.parametrize("fault,message",[("unmatched","no moved"),("wrong-unit","depth in mm"),("recovered","prior gap"),("same-id","distinct identified")])
def test_daily_anchor_uses_actual_independent_complete_interval_metadata(fault,message):
    f,d,c=inputs()
    b=nodes()[0]["parameters"]
    if fault=="unmatched":
        f["time_bounds"].values[-1,0]-=np.timedelta64(1,"h")
        message="true 24-hour"
    elif fault=="wrong-unit":
        d[V].attrs["units"]="mm/day"
    elif fault=="recovered":
        f[V+"__recovered"]=xr.ones_like(f[V],dtype="uint8")
    else:d.attrs["source_id"]=f.attrs["source_id"]
    p=platform_registry().get(A)
    r=p.compatibility(replace(c,parameters={**c.parameters,**b}))
    assert not r.eligible and any(message in why for why in r.reasons)
