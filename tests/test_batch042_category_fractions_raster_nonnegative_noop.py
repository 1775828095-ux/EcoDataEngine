"""Actual UTC category compositions need no repeated raster zero projection."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle

V = "land_cover"
A = "spatial.xarray_fractions"
B = "raster_task.nonnegative"


def ctx():
    lat=30.+.015+.03*np.arange(8); lon=110.+.015+.03*np.arange(8)
    ticks=np.datetime64("2025-07-19T11:20","ns")+np.arange(4)*np.timedelta64(1,"D")
    ii,jj=np.indices((8,8))
    palette=np.where((ii+jj)<6,1.,np.where(ii>jj+1,4.,8.))
    values=np.broadcast_to(palette,(4,8,8)).copy();values[2,0,0]=4.
    ds=xr.Dataset({V:(("time","lat","lon"),values,
          dict(units="1",data_kind="categorical",spatial_semantics="cell_category",physical_variable="land_cover_classification",
               temporal_semantics="instantaneous",flag_values=np.array([1,4,8]),flag_meanings="water grass trees"))},
          coords=dict(time=ticks,lat=lat,lon=lon),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="native classified land survey"))
    ds.time.attrs.update(timezone="UTC")
    return AlgorithmContext((EcoDataBundle(ds),),V,"categorical",tuple((lat[::2]+lat[1::2])/2),tuple((lon[::2]+lon[1::2])/2),
         parameters={"spatial_semantics":"cell_category"},model_constraints={"unit":"1","nonnegative":True})


def run(c,*steps):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(steps),output=steps[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def test_actual_complete_category_fractions_are_retained_without_calling_raster_projection():
    c=ctx();a=dict(id="actual_category_areas",algorithm=A,parents=["source:0"],parameters={})
    b=dict(id="unnecessary_projection",algorithm=B,parents=[a["id"]],parameters={})
    out=run(c,a).data.dataset
    assert out[V].dims==("category","time","lat","lon")
    assert (out[V]>=0.).all()
    np.testing.assert_allclose(out[V].sum("category"),1.,rtol=0,atol=1e-9)
    with pytest.raises(ValueError) as err:
        run(c,a,b)
    details=failure_feedback(err.value)
    assert details["category"]=="no_new_information"
    assert details["no_operation"]["reason_code"]=="VERIFIED_CATEGORY_FRACTIONS_ALREADY_NONNEGATIVE"
    assert details["no_operation"]["retained_values"]==out[V].size and not details["no_operation"]["executed"]
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reopened:
        np.testing.assert_array_equal(out[V],reopened[V]);np.testing.assert_array_equal(out.time,reopened.time)
    # Same data/attributes in detached input do not impersonate a live producer.
    for candidate,steps in ((replace(c,model_constraints={"unit":"1"}), (a,b)),
                            (replace(c,sources=(EcoDataBundle(out),),semantic_type="continuous"),
                             (dict(b,parents=["source:0"]),))):
        with pytest.raises(ValueError) as err:
            run(candidate,*steps)
        assert failure_feedback(err.value)["category"]!="no_new_information"
