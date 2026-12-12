"""New timestamps cannot be filled by fitted Scaling outside actual clock support."""
from dataclasses import replace
import numpy as np
import pytest
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import VAR,physical_grid,pair
from test_batch031_qdm_exact_raster_clock import with_targets

A=("A","bias.xsdba_scaling",["source:0"],{})
B=("B","temporal.raster_nearest",["A"],{})


def test_actual_prior_scaling_before_nearest_must_have_exact_utc_brackets():
    d=physical_grid("2025-06-01",8,instantaneous=True)
    h=physical_grid("2023-06-01",72,instantaneous=True)
    obs=physical_grid("2023-06-01",72,instantaneous=True,reference=True)
    q=d.time.values[3]+np.timedelta64(13,"m")
    c=with_targets(d,[str(q)])
    p=pair(d,h,obs)
    def cooking(pairs,request=()):
        return replace(c,parameters=dict(c.parameters,**pairs,**({"raster_target_times":list(request)} if request else {})))
    y=run(cooking(p),graph(A,B))
    actual=run(cooking(p),graph(A)).data.dataset
    np.testing.assert_array_equal(y.data.dataset[VAR].values[0],actual[VAR].values[3])
    assert [event["outputs"]["field"]["metadata"]["report"]["true_scaling_instant_scope"]
            for event in y.report["trace"] if event["operation"]==B[1]]==[True]
    changed=obs.copy(deep=True);changed[VAR].values[:,2,2]+=1.36
    repeat=run(cooking(pair(d,h,changed)),graph(A,B)).data.dataset
    dd=(repeat[VAR]-y.data.dataset[VAR]).values
    np.testing.assert_allclose(dd[0,2,2],1.36,atol=1.e-8)
    assert np.count_nonzero(abs(dd)>1.e-8)==1
    netcdf(y.data.dataset,VAR)
    for bad in (d.time.values[0]-np.timedelta64(1,"h"),d.time.values[-1]+np.timedelta64(1,"h")):
        with pytest.raises(ValueError,match="Scaling nearest needs finite native UTC anchors"):
            run(cooking(p,[str(bad)]),graph(A,B))
