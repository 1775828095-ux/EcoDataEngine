from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch015_coarse_consistency_exact_interval import fixture,V
from test_raster_pchip_scoped_interval import pipe

def bound(ds):
    for axis in ("lat","lon"):
        q=ds[axis].values
        ds[axis+"_bounds"]=((axis,"edges"),q[:,None]+(q[1]-q[0])*np.array([-.5,.5]))
        ds[axis].attrs["bounds"]=axis+"_bounds"
    return ds

def test_changed_2d_local_median_keeps_actual_grid_and_time_but_does_not_observe_the_area():
    d,ref,c,_=fixture()
    d=bound(d.isel(time=[2]).copy(deep=True)).assign_attrs(source_role="simulation")
    d[V].values[0,1,1]+=.35
    ref=bound(ref).assign_coords(time=d.time.values[0])
    ref.time.attrs.update(timezone="UTC",bounds="time_bounds")
    ref.time_bounds.values[:]=d.time_bounds.values[0]
    c=replace(c,sources=(EcoDataBundle(d),),parameters={"coarse_reference":ref})
    a=dict(id="a",algorithm="spatial.median_filter",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="raster_task.coarse_consistency",parents=["a"],parameters={})
    def run(c,*n):return pipe().run_graph(c,dict(nodes=list(n),output=n[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    z=run(c,a)
    raw=run(c,dict(b,parents=["source:0"]))
    np.testing.assert_array_equal(z[V],median_filter(d[V].values[0],size=3,mode="reflect"))
    assert np.isfinite(raw[V]).all() and float(abs(z[V].values-d[V].values[0]).max())>.1
    assert uses_unverified_centre_support(z,V)
    with pytest.raises(DAGError,match="verified areal support"):
        run(c,a,b)
    f,_=artifact(z,"true-footprint-local-median-not-area.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as again:
        np.testing.assert_array_equal(again[V],z[V])
        np.testing.assert_array_equal(again.time_bounds,d.time_bounds.values[0])
        np.testing.assert_array_equal(again.lat_bounds,d.lat_bounds)
        np.testing.assert_array_equal(again.lon_bounds,d.lon_bounds)
        assert uses_unverified_centre_support(again,V)
    constant=d.copy(deep=True)
    constant[V].values[:]=.27
    same=run(replace(c,sources=(EcoDataBundle(constant),)),a)
    np.testing.assert_array_equal(same[V],constant[V].values[0])
    assert not uses_unverified_centre_support(same,V)
