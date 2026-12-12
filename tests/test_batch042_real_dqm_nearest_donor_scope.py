"""Real prior-only DQM supports a distinct in-window query, not endpoint extrapolation."""
from dataclasses import replace
import numpy as np
import pytest
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import VAR,physical_grid,pair
from test_batch031_qdm_exact_raster_clock import with_targets

A=("A","bias.xsdba_dqm",["source:0"],dict(adjustment_kind="+",nquantiles=10))
B=("B","temporal.raster_nearest",["A"],{})


def test_actual_dqm_before_nearest_uses_actual_instants_and_never_endpoints_outside():
    d=physical_grid("2025-06-01",33,instantaneous=True)
    h=physical_grid("2023-06-01",96,instantaneous=True)
    obs=physical_grid("2023-06-01",96,instantaneous=True,reference=True)
    q=d.time.values[7]+np.timedelta64(13,"m")
    c=with_targets(d,[str(q)])
    p=pair(d,h,obs)
    def query(p,dates=None):
        return replace(c,parameters=dict(c.parameters,**p,**({"raster_target_times":dates} if dates else {})))
    z=run(query(p),graph(A,B))
    raw=run(query(p),graph(A)).data.dataset
    np.testing.assert_array_equal(z.data.dataset[VAR].values[0],raw[VAR].values[7])
    assert any(e["outputs"]["field"]["metadata"]["report"]["true_dqm_instant_scope"]
               for e in z.report["trace"] if e["operation"]==B[1])
    modified=obs.copy(deep=True);modified[VAR].values[:,2,2]+=1.36
    newer=run(query(pair(d,h,modified)),graph(A,B)).data.dataset
    dt=(newer[VAR]-z.data.dataset[VAR]).values
    np.testing.assert_allclose(dt[0,2,2],1.36,atol=1.e-9)
    assert np.count_nonzero(abs(dt)>1.e-9)==1
    netcdf(z.data.dataset,VAR)
    for bad in (d.time.values[0]-np.timedelta64(1,"h"),d.time.values[-1]+np.timedelta64(1,"h")):
        with pytest.raises(ValueError,match="DQM nearest needs finite native UTC anchors"):
            run(query(p,[str(bad)]),graph(A,B))
