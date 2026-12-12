"""Legacy cubic keeps a genuine unknown daily interval for the verified site to repair."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch032_raster_nearest_daily_station import V, TAKE, fixture, node, run

A="raster_task.spatial.xarray_cubic"
B="reconstruction.daily_nearest"


def grid():
    raw,c=fixture("12:00")
    y,x=np.linspace(34.11,34.67,7),np.linspace(-120.14,-119.53,7)
    orig=raw.drop_vars(V).assign_coords(lat=y,lon=x)
    ix,iy=np.meshgrid(x+120,y-34)
    val=2.+.106*np.arange(5)[:,None,None]+.14*ix+.22*iy+.068*ix*iy
    val[2]=np.nan
    orig[V]=(("time","lat","lon"),val,raw[V].attrs)
    return orig,replace(c,sources=(EcoDataBundle(orig),),target_lat=(34.30,34.49,34.60),
                        target_lon=(-120.0,-119.79,-119.68))


def steps():
    return node("a",A,"source:0"),node("site",TAKE,"a",series_kind="daily_precipitation"),node("b",B,"site")


def test_cubic_actual_original_utc_interval_and_new_station_gap():
    d,c=grid();a,x,b=steps()
    upstream=run(c,a);assert upstream[V].isel(time=2).isnull().all().item()
    np.testing.assert_array_equal(upstream.time_bounds,d.time_bounds)
    assert upstream[V].attrs["source_role"]=="model_estimate" and upstream[V].attrs["spatial_semantics"]=="grid_estimate"
    f=run(c,a,x,b)
    original_nearest=(int(abs(d.lat-34.41).argmin().item()),int(abs(d.lon+119.88).argmin().item()))
    q=d.copy(deep=True);q[V].values[1]+=1.25;q[V].values[1,*original_nearest]-=1.25
    new=replace(c,sources=(EcoDataBundle(q),))
    altered=run(new,a,x,b)
    assert abs((altered[V]-f[V]).isel(time=2).item())>.05
    raw=dict(x,parents=["source:0"])
    assert np.isclose(run(new,raw,b)[V].isel(time=2).item(),run(c,raw,b)[V].isel(time=2).item())
    with xr.open_dataset(BytesIO(f.to_netcdf())) as back:
        np.testing.assert_array_equal(back.time_bounds,d.time_bounds)
        np.testing.assert_array_equal(back[V],f[V])
        assert back[V+"__recovered"].sum().item()==1


@pytest.mark.parametrize("fault,message",[
    ("known-plane-hole","not partially"),("non24h","Time bounds"),("protected","Protected evaluation"),
    ("not-area-data","station geometry")
])
def test_cubic_refuses_out_of_scope_native_inputs(fault,message):
    d,c=grid();a,x,b=steps();d=d.copy(deep=True)
    if fault=="known-plane-hole":d[V].values[1,3,3]=np.nan
    elif fault=="non24h":d.time_bounds.values[1,1]-=np.timedelta64(1,"h")
    elif fault=="protected":d.attrs["split"]="holdout"
    else:d.attrs["source_role"]="measured"
    with pytest.raises(DAGError,match=message):
        run(replace(c,sources=(EcoDataBundle(d),)),a,x,b)
