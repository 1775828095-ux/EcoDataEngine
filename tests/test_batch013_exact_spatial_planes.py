from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import hour, ctx, pipe, L, X, VAR


def sel(app, indexes, out="spatial.median_filter"):
    return dict(nodes=[dict(id="a",algorithm="bridge.select_time",parents=["source:0"],
                            parameters={"timestamps":[str(app.time.values[i]) for i in indexes]}),
                       dict(id="b",algorithm=out,parents=["a"],parameters={})],output="b")


def test_local_median_exact_one_real_time_retains_its_cf_bounds():
    app=hour()
    app[VAR].values[2,3,3]+=10
    p=pipe()
    graph=sel(app,[2])
    output=p.run_graph(ctx(app),graph,auto_bridge=False).data.dataset
    np.testing.assert_allclose(output[VAR],median_filter(app[VAR].values[2],size=3,mode="reflect"))
    assert not np.allclose(output[VAR],app[VAR].values[2])
    assert output.time.dims==() and output.time.values==app.time.values[2]
    np.testing.assert_array_equal(output.time_bounds,app.time_bounds.values[2])
    altered=app.copy(deep=True)
    altered[VAR].values[2]+=1.2
    altered[VAR].values[5]+=10.0
    other=p.run_graph(ctx(altered),graph,auto_bridge=False).data.dataset
    np.testing.assert_allclose(other[VAR]-output[VAR],1.2,atol=1e-9)
    assert output[VAR].attrs["spatial_semantics"]=="grid_estimate"
    with xr.open_dataset(BytesIO(output.to_netcdf())) as reopened:
        xr.testing.assert_equal(output[VAR],reopened[VAR])
        xr.testing.assert_equal(output.time_bounds,reopened.time_bounds)
    with pytest.raises(DAGError,match="Explicit single labelled raster time"):
        p.run_graph(ctx(app),sel(app,[2,3]),auto_bridge=False)
    unknown=app.copy(deep=True); unknown.attrs.pop("time_basis");unknown.time.attrs.pop("timezone")
    with pytest.raises(DAGError,match="verified UTC instant"):
        p.run_graph(ctx(unknown),sel(unknown,[2]),auto_bridge=False)


def rain(n=6):
    app=hour(n).rename({VAR:"precip"})
    app.precip.attrs.update(units="mm/day",physical_variable="precipitation_rate",
                            physical_definition="nonnegative interval mean precipitation rate")
    y,x=np.indices((len(L),len(X)))
    vals=.7+.1*y[None]+.11*x[None]+.08*np.arange(n)[:,None,None]
    vals[:,2,3]=-.28
    app.precip.values[:]=vals
    return app


def test_true_single_aggregate_reaches_nonnegative_raster_only_with_physical_declaration():
    p=pipe()
    app=rain()
    graph=dict(nodes=[dict(id="a",algorithm="temporal.semantic_resample",parents=["source:0"],
                           parameters=dict(target_time_frequency="6h")),
                      dict(id="b",algorithm="raster_task.nonnegative",parents=["a"],parameters={})],output="b")
    c=AlgorithmContext((EcoDataBundle(app),),"precip","continuous",tuple(L),tuple(X),
                       model_constraints={"unit":"mm/day","nonnegative":True})
    o=p.run_graph(c,graph,auto_bridge=False).data.dataset
    np.testing.assert_allclose(o.precip,np.maximum(app.precip.values.mean(axis=0),0.),atol=1e-10)
    assert o.time.dims==() and o.time.values==app.time.values[0]
    np.testing.assert_array_equal(o.time_bounds,[app.time.values[0],app.time_bounds.values[-1,1]])
    altered=app.copy(deep=True);altered.precip.values[2,2,3]=1.88
    moved=p.run_graph(replace(c,sources=(EcoDataBundle(altered),)),graph,auto_bridge=False).data.dataset
    d=(moved.precip-o.precip).values
    assert abs(d[2,3]-.08)<1e-10 and np.count_nonzero(abs(d)>1e-10)==1
    with xr.open_dataset(BytesIO(o.to_netcdf())) as reopened:
        xr.testing.assert_equal(o.precip,reopened.precip)
        xr.testing.assert_equal(o.time_bounds,reopened.time_bounds)
    with pytest.raises(DAGError,match="explicitly nonnegative physical quantity"):
        p.run_graph(replace(c,model_constraints={"unit":"mm/day"}),graph,auto_bridge=False)
    two=rain(12)
    with pytest.raises(DAGError,match="Explicit single labelled raster time"):
        p.run_graph(replace(c,sources=(EcoDataBundle(two),)),graph,auto_bridge=False)
