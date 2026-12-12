from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch015_coarse_consistency_exact_interval import fixture,V
from test_raster_pchip_scoped_interval import pipe

def bound(ds):
    for axis in ("lat","lon"):
        x=ds[axis].values
        ds[axis+"_bounds"]=((axis,"edges"),x[:,None]+(x[1]-x[0])*np.array([-.5,.5]))
        ds[axis].attrs["bounds"]=axis+"_bounds"
    return ds

def test_native_nearest_keeps_exact_selected_cf_area_for_independent_coarse_witness():
    d,reference,c,_=fixture()
    d=bound(d).assign_attrs(source_role="simulation");ref=bound(reference)
    t=d.time.values[2]
    ref=ref.assign_coords(time=t);ref.time.attrs.update(timezone="UTC",bounds="time_bounds")
    ref.time_bounds.values[:]=[t,t+np.timedelta64(1,"h")]
    c=replace(c,sources=(EcoDataBundle(d),),parameters={"coarse_reference":ref,"raster_target_times":[str(t)]})
    a=dict(id="a",algorithm="temporal.raster_nearest",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="raster_task.coarse_consistency",parents=["a"],parameters={})
    def run(c,*n):return pipe().run_graph(c,dict(nodes=list(n),output=n[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    aout=run(c,a)
    np.testing.assert_array_equal(aout.time_bounds,d.time_bounds.values[2:3])
    np.testing.assert_array_equal(aout.lat_bounds,d.lat_bounds)
    np.testing.assert_array_equal(aout.lon_bounds,d.lon_bounds)
    y=run(c,a,b)
    ly=overlap_weights(grid_edges(d,"lat"),grid_edges(ref,"lat"),True)
    lx=overlap_weights(grid_edges(d,"lon"),grid_edges(ref,"lon"))
    np.testing.assert_allclose(ly@y[V].values@lx.toarray().T,ref[V],atol=1.e-6,rtol=0)
    dd=d.copy(deep=True);dd[V].values[2,1,1]+=.35
    changed=run(replace(c,sources=(EcoDataBundle(dd),)),a,b)
    assert float(abs(changed[V]-y[V]).max())>.1
    with pytest.raises(DAGError,match="cannot move an interval"):
        run(replace(c,parameters=dict(c.parameters,raster_target_times=[str(t+np.timedelta64(20,"m"))])),a,b)
    bogus=d.assign_attrs(areal_support_status="unverified_centre_estimate")
    assert "lat_bounds" not in run(replace(c,sources=(EcoDataBundle(bogus),)),a)
    with pytest.raises(DAGError):
        run(replace(c,sources=(EcoDataBundle(bogus),)),a,b)
    f,_=artifact(y,"actual-independent-native-area-coarse-qp.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as reread:
        np.testing.assert_allclose(reread[V],y[V],rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(reread.time_bounds,ref.time_bounds)
