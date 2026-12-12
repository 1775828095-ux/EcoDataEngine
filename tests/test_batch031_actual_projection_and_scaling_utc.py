"""Retain true model repair provenance and only interpolate real corrected UTC instants."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import hour,ctx,VAR
from test_batch027_affine_and_eqm_physical_routes import physical_grid,pair


def step(i,a,parent,**params):
    return dict(id=i,algorithm=a,parents=[parent],parameters=params)


def run(c,*steps):
    r=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(steps),output=steps[-1]['id']),
        auto_bridge=False,allow_method_replanning=False)
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return r.data.dataset


def test_real_original_linear_gap_then_nonnegative_projection_keeps_verified_mask():
    v="pm25";d=hour(1).rename({VAR:v})
    d[v].attrs.update(physical_variable="pm25_mass_concentration",units="ug/m^3",data_kind="continuous")
    d.attrs.update(source_role="model_estimate",source_id="identified-original-modeled-centres")
    d[v].values[:]=3.
    arm=[(1,2),(2,1),(2,3),(3,2)]
    for i,j in arm:d[v].values[0,i,j]=-.75
    d[v].values[0,2,2]=np.nan
    c=AlgorithmContext((EcoDataBundle(d),),v,"continuous",tuple(d.lat.values),tuple(d.lon.values),
                      model_constraints={"unit":"ug/m^3","nonnegative":True})
    A=step("recover","reconstruction.grid_gap_linear","source:0",grid_gap_interior_only=True,grid_gap_recovery=True)
    B=step("project","raster_task.nonnegative","recover")
    q=run(c,A,B)
    assert q[v].values[2,2]==0
    assert np.argwhere(q.grid_gap_recovered.values).tolist()==[[2,2]]
    np.testing.assert_array_equal(q.time_bounds,d.time_bounds.values[0])
    for i,j in arm:d[v].values[0,i,j]+=1.65
    z=run(replace(c,sources=(EcoDataBundle(d),)),A,B)
    assert z[v].values[2,2]==pytest.approx(.9)
    data,_,_=export_dataset_as(q,"bounded_gap_then_physical_projection","NetCDF",v)
    with xr.open_dataset(BytesIO(data)) as out:
        xr.testing.assert_equal(out[v],q[v])
        xr.testing.assert_equal(out.grid_gap_recovered,q.grid_gap_recovered)
        assert out.time.attrs["bounds"]=="time_bounds"
    with pytest.raises(DAGError,match="explicitly nonnegative"):
        run(replace(c,model_constraints={"unit":"ug/m^3"}),A,B)


@pytest.mark.parametrize("kind,pattern",[(None,None),("interval","requires actual instantaneous values"),("edge","finite actual UTC anchors")])
def test_actual_scaling_and_raster_linear_instant_clock(kind,pattern):
    instantaneous=kind!="interval"
    old=physical_grid("2022-06-01",240,instantaneous=instantaneous)
    reference=physical_grid("2022-06-01",240,reference=True,instantaneous=instantaneous)
    original=physical_grid("2025-07-01",10,instantaneous=instantaneous)
    times=original.time.values[1:]-np.timedelta64(30,"m")
    if kind=="edge":times=np.array([original.time.values[-1]+np.timedelta64(30,"m")])
    c=replace(ctx(original),parameters=dict(pair(original,old,reference),raster_target_times=[str(t) for t in times]))
    A=step("scaling","bias.xsdba_scaling","source:0",adjustment_kind="+")
    B=step("interior","temporal.raster_linear","scaling")
    if pattern:
        with pytest.raises(DAGError,match=pattern):run(c,A,B)
        return
    a=run(c,A)
    out=run(c,A,B)
    np.testing.assert_allclose(out[VAR],.5*(a[VAR].values[:-1]+a[VAR].values[1:]),rtol=0,atol=1e-9)
    np.testing.assert_array_equal(out.time,times)
    assert out.time.attrs["timezone"]=="UTC" and "time_bounds" not in out
    moved=original.copy(deep=True);moved[VAR].values[3,2,4]+=.8
    altered=run(replace(c,sources=(EcoDataBundle(moved),)),A,B)
    delta=np.zeros_like(out[VAR].values);delta[2:4,2,4]=.4
    np.testing.assert_allclose(altered[VAR]-out[VAR],delta,rtol=0,atol=1e-9)
    data,_,_=export_dataset_as(out,"strictly_bracketed_instants","NetCDF",VAR)
    with xr.open_dataset(BytesIO(data)) as checked:
        xr.testing.assert_equal(checked[VAR],out[VAR])
        assert checked.time.attrs["timezone"]=="UTC"
