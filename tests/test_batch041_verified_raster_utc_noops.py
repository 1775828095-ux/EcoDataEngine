"""Same real epoch or complete grid is a tracked skip, not A→B numerical."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe
from test_gp_residual import case as fresh_gp


def execute(c,*nodes):
    return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
                            allow_method_replanning=False)


def node(key,op,parent,**params):
    return dict(id=key,algorithm=op,parents=[parent],parameters=params)


@pytest.mark.parametrize("producer,successor",[
    ("station.metpy_linear","reconstruction.grid_gap_cubic"),
    ("station.pykrige_universal","reconstruction.prior_grid_forest"),
])
def test_finite_instantaneous_measured_grid_has_no_second_gap(producer,successor):
    d=hour(1).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous")
    t=pd.Timestamp(d.time.values[0])
    points=[(30.07,110.07),(30.07,111.93),(31.93,110.07),(31.93,111.93),(30.35,110.86),(31.58,111.25)]
    pairs=pd.DataFrame(dict(latitude=[v[0] for v in points],longitude=[v[1] for v in points],time=t,
        station_id=[f"separate-station-{j}" for j in range(len(points))],value=[281.2,282.3,283.1,285.5,282.8,284.],
        split="train",qc_flag="VALID",unit="K",variable="air_temperature"))
    pairs.attrs.update(source_id="actual-independent-fit",source_role="measured",time_basis="UTC",
                       temporal_semantics="instantaneous",crs="EPSG:4326")
    c=replace(ctx(d),observations=pairs,parameters={"observation_crs":"EPSG:4326","observation_time_basis":"UTC",
                                                    "variogram_model":"linear","grid_gap_recovery":True})
    a=node("A",producer,"source:0")
    kw={"grid_predictor_features":["known_covariate"]} if successor.endswith("forest") else {}
    b=node("B",successor,"A",**kw)
    real=execute(c,a).data.dataset
    np.testing.assert_allclose(execute(replace(c,observations=pairs.assign(value=pairs.value+1.42)),a).data.dataset[VAR]
                               -real[VAR],1.42,atol=1.e-8)
    with pytest.raises(DAGError,match="no remaining cells") as e:
        execute(c,a,b)
    assert e.value.trace[-1]["executed"] is False
    assert e.value.details["no_operation"]["cells_to_reconstruct"]==0
    with pytest.raises(DAGError,match="Timed two-dimensional rectilinear") as denied:
        execute(replace(c,sources=(EcoDataBundle(real),)),dict(b,parents=["source:0"]))
    assert denied.value.details["kind"]!="no_new_information"


def test_gp_native_conditioning_utc_noop_requires_same_undisplaced_label():
    c=fresh_gp()
    d=c.sources[0].dataset.copy(deep=True)
    d=d.assign_coords(time=np.datetime64("2020-01-01T12:30"))
    d.attrs.update(source_id="real-background-role",source_role="simulation",time_basis="UTC")
    d.v.attrs.update(temporal_semantics="instantaneous",source_role="simulation")
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    t=d.time.values
    q=c.observations.assign(time=pd.Timestamp(t))
    q.attrs.update(source_id="independent-ground-observations",source_role="measured",time_basis="UTC",
                   temporal_semantics="instantaneous")
    c=replace(c,sources=(EcoDataBundle(d),),observations=q)
    a=node("A","fusion.gp_residual","source:0")
    b=node("B","bridge.select_time","A",timestamps=[str(t)])
    y=execute(c,a).data.dataset
    with pytest.raises(DAGError) as e:
        execute(c,a,b)
    assert e.value.details["no_operation"]["reason_code"]=="EXACT_SINGLE_UTC_GP_RESIDUAL_SNAPSHOT"
    assert e.value.trace[-1]["executed"] is False
    for want in ([str(t+np.timedelta64(1,"h"))],[str(t)+"+08:00"],[str(t),str(t)]):
        with pytest.raises(DAGError,match="labelled time"):
            execute(c,a,dict(b,parameters={"timestamps":want}))
    with pytest.raises(DAGError,match="labelled time"):
        execute(replace(c,sources=(EcoDataBundle(y),)),dict(b,parents=["source:0"]))


def test_bounded_ordinary_nearest_keeps_exact_original_cf_without_second_execution():
    d=hour(1)
    t=d.time.values[0]
    c=replace(ctx(d),parameters={"raster_target_times":[str(t)]})
    a=node("A","raster_task.station.pykrige_ordinary","source:0")
    b=node("B","temporal.raster_nearest","A")
    y=execute(c,a).data.dataset
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError,match="only explicitly requested") as e:
        execute(c,a,b)
    assert e.value.details["no_operation"]["preserved_original_interval"]
    assert e.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="Timed rectilinear raster"):
        execute(replace(c,parameters={"raster_target_times":[str(t+np.timedelta64(1,"h"))]}),a,b)
