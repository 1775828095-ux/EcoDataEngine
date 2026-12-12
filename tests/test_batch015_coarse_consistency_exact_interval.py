from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import overlap_weights
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import pipe
L=[31.25,31.75,32.25,32.75]; X=[110.25,110.75,111.25,111.75]
V="aod"

def fixture(n=6):
    times=np.datetime64("2025-07-01T00:00","ns")+np.arange(n)*np.timedelta64(1,"h")
    yy,xx=np.indices((4,4))
    field=.2+.012*yy[None]+.024*xx[None]+.002*yy[None]*xx[None]+.003*np.arange(n)[:,None,None]
    fa=dict(units="1",spatial_semantics="cell_mean",physical_variable="aerosol_optical_depth",
            physical_definition="Aerosol optical-depth cell mean",temporal_semantics="interval_mean",data_kind="continuous")
    app=xr.Dataset({V:(("time","lat","lon"),field,fa),
                    "time_bounds":(("time","bnds"),np.stack([times,times+np.timedelta64(1,"h")],axis=1))},
        coords=dict(time=times,lat=L,lon=X),attrs=dict(crs="EPSG:4326",source_id="fine-model-with-known-support",time_basis="UTC"))
    app.time.attrs.update(timezone="UTC",bounds="time_bounds")
    ref=xr.Dataset({V:(("lat","lon"),np.array([[.322,.343],[.29,.361]]),fa),
                   "time_bounds":(("bnds",),[times[0],times[0]+np.timedelta64(6,"h")])},
        coords=dict(time=times[0],lat=[31.5,32.5],lon=[110.5,111.5]),
        attrs=dict(crs="EPSG:4326",source_id="independent-known-coarse-instrument",time_basis="UTC",source_role="measured"))
    ref.time.attrs.update(timezone="UTC",bounds="time_bounds")
    for ds in (app,ref):
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2025-07-01"
    c=AlgorithmContext((EcoDataBundle(app),),V,"continuous",tuple(L),tuple(X),
                       parameters={"coarse_reference":ref},model_constraints={"unit":"1","nonnegative":True})
    g=dict(nodes=[dict(id="a",algorithm="temporal.semantic_resample",parents=["source:0"],parameters=dict(target_time_frequency="6h")),
                  dict(id="b",algorithm="raster_task.coarse_consistency",parents=["a"],parameters={})],output="b")
    return app,ref,c,g


def test_actual_single_time_aggregate_constrains_independent_coarse_field_and_keeps_A_values():
    p=pipe();app,ref,c,g=fixture()
    out=p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False).data.dataset
    ly=overlap_weights(np.arange(31,33.1,.5),[31.,32.,33.],True)
    lx=overlap_weights(np.arange(110,112.1,.5),[110.,111.,112.])
    def area(x):return ly@np.asarray(x)@lx.toarray().T
    assert out.time.dims==() and out.time.values==app.time.values[0]
    np.testing.assert_array_equal(out.time_bounds.values,ref.time_bounds.values)
    np.testing.assert_allclose(area(out[V]),ref[V],atol=1e-6,rtol=0)
    ch=app.copy(deep=True);ch[V].values[1,1,0]+=.36
    moved=p.run_graph(replace(c,sources=(EcoDataBundle(ch),)),g,auto_bridge=False,allow_method_replanning=False).data.dataset
    delta=(moved[V]-out[V]).values
    assert .039<delta[1,0]<.06 and np.max(abs(delta[2:,:]))<1e-6
    np.testing.assert_allclose(area(moved[V]),ref[V],atol=1e-6,rtol=0)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as readback:
        xr.testing.assert_allclose(readback[V],out[V]);xr.testing.assert_equal(readback.time_bounds,out.time_bounds)
    two,_,_,_=fixture(12)
    with pytest.raises(DAGError,match="Explicit single labelled raster time"):
        p.run_graph(replace(c,sources=(EcoDataBundle(two),)),g,auto_bridge=False)
    wrong=ref.copy(deep=True);wrong.time_bounds.values[-1]+=np.timedelta64(2,"h")
    with pytest.raises(DAGError,match="identical actual temporal bounds"):
        p.run_graph(replace(c,parameters={"coarse_reference":wrong}),g,auto_bridge=False)
    held=ref.assign_attrs(split="holdout")
    with pytest.raises(DAGError,match="Locked scoring observations"):
        p.run_graph(replace(c,parameters={"coarse_reference":held}),g,auto_bridge=False)
