from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import ctx, hour,pipe,VAR
from test_batch047_bounded_nearest_preserves_true_area_for_coarse import bound

def test_complete_native_independent_visible_stays_unrun_for_cubic_gap_only_at_actual_utc():
    fine=bound(hour(7).drop_vars("time_bounds"))
    fine.time.attrs.pop("bounds")
    fine[VAR].attrs.update(temporal_semantics="instantaneous",physical_definition="actual native temperature at fixed height")
    fine.attrs.update(source_id="actual-native-fine",source_role="simulation")
    # Separate broader native coarse source. No perturbation or remote data.
    coarse=fine[[VAR]].interp(lat=np.linspace(29.8,32.2,4),lon=np.linspace(109.8,112.2,4),kwargs={"fill_value":"extrapolate"})
    coarse[VAR].values+=.23
    coarse.attrs.update(source_id="actual-independent-coarse")
    c=replace(ctx(fine),sources=(EcoDataBundle(fine),EcoDataBundle(coarse)),
              target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values),
              parameters=dict(raster_target_times=list(map(str,fine.time.values))))
    a=dict(id="a",algorithm="fusion.visible_anchor_residual",parents=["source:0","source:1"],
           parameters={"fine_index":0,"residual_strength":.7})
    b=dict(id="b",algorithm="reconstruction.grid_gap_cubic",parents=["a"],
           parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})
    def run(c,*n):return pipe().run_graph(c,dict(nodes=list(n),output=n[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    y=run(c,a).data.dataset
    assert np.isfinite(y[VAR]).all()
    with pytest.raises(DAGError) as skipped:
        run(c,a,b)
    proof=skipped.value.details["no_operation"]
    assert not proof["executed"] and proof["cells_to_reconstruct"]==0 and proof["native_true_utc_labels"]==7
    for alt in (replace(c,parameters=dict(raster_target_times=list(map(str,fine.time.values+np.timedelta64(20,"m"))))),
                replace(c,sources=(c.sources[0],EcoDataBundle(coarse.assign_attrs(source_id=fine.attrs["source_id"]))))):
        with pytest.raises(DAGError) as refused:run(alt,a,b)
        assert refused.value.details.get("kind")!="no_new_information"
    with pytest.raises(DAGError) as detached:
        run(replace(c,sources=(EcoDataBundle(y),)),dict(b,parents=["source:0"]))
    assert detached.value.details.get("kind")!="no_new_information"
