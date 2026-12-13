"""Sparse weights must never hide an unbounded dense intermediate."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import legacy_daily_conservative_station as area
from ecodata.algorithms import raster_reconstruction_task as coordinates
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_remediation50_cycle008_conservative_station import area_oracle,declare

V="precip"


def geometry(shape):
    center=[np.linspace(lo+.5/n,lo+1.-.5/n,n) for lo,n in zip((63.,-45.),shape)]
    coords=dict(zip(("lat","lon"),center))
    shape_ds=xr.Dataset(coords=coords,attrs=dict(crs="EPSG:4326"))
    return declare(shape_ds,coords,{a:1./n for a,n in zip(coords,shape)})


def context(source_shape,target_shape):
    source,target=(geometry(shape) for shape in (source_shape,target_shape))
    t=pd.date_range("2025-02-12",periods=2,freq="D")
    raw=source.assign_coords(time=t).assign_attrs(source_id="bounded-raw-daily-area",source_role="simulation",time_basis="UTC")
    y,x=np.meshgrid(source.lat.values,source.lon.values,indexing="ij")
    # Positive, nonlinear, spatially nontrivial true inputs, two UTC days.
    values=2.+np.cos(y[None,...]*.6+x[None,...]*.9)+(.19+np.arange(2)[:,None,None])*(1.+np.sin(x))
    raw[V]=(("time","lat","lon"),values,dict(units="mm/day",spatial_semantics="cell_mean",
         physical_variable="precipitation_amount",physical_definition="CF daily water equivalent area means",temporal_semantics="accumulation"))
    raw["time_bounds"]=(("time","nbounds"),np.column_stack([t,t+pd.Timedelta(days=1)]))
    raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="days since 2000-01-01"
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",target_lat=tuple(target.lat.values),
        target_lon=tuple(target.lon.values),parameters=dict(target_grid=target,**{area.KEY:area.TOKEN}))
    return c,raw,target


@pytest.mark.parametrize("source_shape,target_shape,axis", [
    ((4,88),(77,3),"longitude"),
    ((88,4),(3,77),"latitude"),
])
def test_C8_exact_daily_area_chooses_cheapest_axis_and_preserves_NetCDF(source_shape,target_shape,axis):
    ctx,raw,target=context(source_shape,target_shape)
    q=platform_registry().get(area.A).run(ctx)
    assert q.report["first_axis_sweep"]==axis and q.report["intermediate_plane_cells"]==12
    assert q.report[area.REPORT] and q.report["declared_source_and_target_cell_bounds"]
    expected=area_oracle(raw,target)
    written=artifact(q.data.dataset,"actual-opposite-sweep",V)[0][1]
    with xr.open_dataset(BytesIO(written)) as reopen:
        assert np.ptp(reopen[V].isel(time=0).values)>.1
        np.testing.assert_allclose(reopen[V],expected,rtol=0,atol=2.e-11)
        np.testing.assert_array_equal(reopen.time_bounds,raw.time_bounds)
        for dim in ("lat","lon"):
            name=target[dim].attrs["bounds"]
            np.testing.assert_array_equal(reopen[name],target[name])
        assert reopen[V].attrs["source_role"]=="model_estimate"
        assert reopen[V].attrs["spatial_semantics"]=="cell_mean"


@pytest.mark.parametrize("ss,ts,answer",[
    ((2,400_000),(400_000,2),("longitude",4)),
    ((400_000,2),(2,400_000),("latitude",4)),
])
def test_C8_unsafe_naive_cross_plane_selects_small_order_from_dimensions_only(ss,ts,answer):
    assert np.prod(ss)*2<2_000_000 and np.prod(ts)*2<2_000_000
    assert max(ts[0]*ss[1],ss[0]*ts[1])==160_000_000_000  # Never built.
    assert area._sweep_order(ss,ts)==answer


@pytest.mark.parametrize("case,reason",[
    ("target-area-too-large","bounded cell budget"),
    ("target-carries-other-values","only its approved CF"),
])
def test_C8_reject_bad_target_metadata_before_sparse_weights(case,reason,monkeypatch):
    ctx,_,tgt=context((4,4),(3,3))
    if case=="target-area-too-large":
        # Axes and their 2-column bounds only, never allocate the target map.
        tgt=geometry((1300,1000))
    else:
        tgt["donated_station_measurements"]=(("lat",),np.array([1.,2.,3.]))
    ctx=replace(ctx,target_lat=tuple(tgt.lat.values),target_lon=tuple(tgt.lon.values),
                parameters={**ctx.parameters,"target_grid":tgt})
    def no_weights(*_,**__):
        pytest.fail("Invalid target reached sparse weight construction")
    monkeypatch.setattr(coordinates,"overlap_weights",no_weights)
    with pytest.raises(SchemaError,match=reason):
        area.geometry(ctx)
