from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import ctx, hour, pipe,VAR

@pytest.mark.parametrize("a,b",[
    ("raster_task.spatial.nearest","reconstruction.grid_gap_nearest"),
    ("raster_task.station.pykrige_ordinary","reconstruction.grid_gap_linear"),
])
def test_changed_interior_finite_result_at_real_original_hour_does_not_need_gap_repair(a,b):
    d=hour(1)
    c=ctx(d)
    z=dict(id="A",algorithm=a,parents=["source:0"],parameters={})
    q=dict(id="B",algorithm=b,parents=["A"],parameters={"grid_gap_recovery":True})
    def run(c,*n):return pipe().run_graph(c,dict(nodes=list(n),output=n[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    y=run(c,z).data.dataset
    assert y.time.ndim==0 and np.isfinite(y[VAR]).all()
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError) as done:run(c,z,q)
    receipt=done.value.details["no_operation"]
    assert receipt["executed"] is False and receipt["cells_to_reconstruct"]==0
    for moved in ([str(y.time.values+np.timedelta64(1,"h"))],
                  [str(y.time.values),str(y.time.values)],
                  [str(y.time.values)+"+08:00"]):
        with pytest.raises(DAGError) as error:run(replace(c,parameters={"raster_target_times":moved}),z,q)
        assert error.value.details.get("kind")!="no_new_information"
    with pytest.raises(DAGError) as naked:run(replace(c,sources=(EcoDataBundle(y),)),dict(q,parents=["source:0"]))
    assert naked.value.details.get("kind")!="no_new_information"
    d[VAR].values[0,2,2]=np.nan
    actual=run(replace(c,sources=(EcoDataBundle(d),)),dict(q,parents=["source:0"], parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})).data.dataset
    assert np.isfinite(actual[VAR]).all()
    assert actual.grid_gap_recovered.sum().item()==1
