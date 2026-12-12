from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch034_temporal_bounded_raster_footprint import grid
from test_gp_residual import case
from test_raster_pchip_scoped_interval import VAR,ctx,pipe


@pytest.mark.parametrize("algorithm,interval", [("raster_task.spatial.nearest",True),("fusion.gp_residual",False),("station.pykrige_ordinary",False)])
def test_real_single_exact_utc_nearest_does_not_recreate_a_snapshot(algorithm,interval):
    if interval:
        d=grid(1)
        c=ctx(d)
        t=d.time.values[0]
    else:
        c=case()
        d=c.sources[0].dataset
        d.v.attrs.update(temporal_semantics="instantaneous")
        d.time.attrs.update(time_basis="UTC")
        c.observations.attrs.update(time_basis="UTC",temporal_semantics="instantaneous")
        if algorithm == "station.pykrige_ordinary":
            c.observations["value"]=[11.5,12.1,11.9,12.6]
        t=d.time.values
    a=dict(id="A",algorithm=algorithm,parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="temporal.raster_nearest",parents=["A"],parameters={})
    g=dict(nodes=[a,b],output="B")
    p=pipe()
    def configure(wanted):
        return replace(c,parameters=dict(c.parameters,raster_target_times=wanted))
    real=p.run_graph(c,dict(nodes=[a],output="A"),auto_bridge=False).data.dataset
    assert real.time.values==t
    with pytest.raises(DAGError) as exact:
        p.run_graph(configure([str(t)]),g,auto_bridge=False,allow_method_replanning=False)
    info=exact.value.details["no_operation"]
    assert exact.value.details["kind"]=="no_new_information" and not info["executed"]
    assert info["preserved_original_interval"] is interval
    for wanted in ([str(t+np.timedelta64(1,"h"))], [str(t),str(t)], [str(t)+"+08:00"]):
        with pytest.raises(DAGError,match="Timed rectilinear raster required"):
            p.run_graph(configure(wanted),g,auto_bridge=False,allow_method_replanning=False)
    recalled=replace(configure([str(t)]),sources=(EcoDataBundle(real),))
    with pytest.raises(DAGError,match="Timed rectilinear raster required"):
        p.run_graph(recalled,dict(nodes=[dict(b,parents=["source:0"])],output="B"),
                    auto_bridge=False,allow_method_replanning=False)
