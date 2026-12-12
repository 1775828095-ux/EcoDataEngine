"""B41 prior case: a live FVC clip must not authorize non-overlapping UTC data."""
from dataclasses import replace
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch035_two_source_verified_visible_time import fixture,VAR


def test_live_clip_direct_visible_disallows_outside_coarse_support():
    context,_,clock=fixture(False)
    f,coarse=(x.dataset.copy(deep=True) for x in context.sources)
    for ds in (f,coarse):
        ds[VAR].values[:]=(ds[VAR].values-272)*.02
        ds[VAR].attrs.update(physical_variable="fractional_vegetation_cover",units="1",
            physical_definition="native instantaneous vegetation cover at actual model centres")
    f[VAR].values[1,2,2]=-.02
    t=clock[[1,2,3,5]]
    ctx=replace(context,sources=(EcoDataBundle(f),EcoDataBundle(coarse)),
        model_constraints={"unit":"1","nonnegative":True},parameters={"raster_target_times":list(map(str,t))})
    a=("A","constraint.series_nonnegative",["source:0"],{})
    b=("B","fusion.visible_anchor_residual",["A","source:1"],{"fine_index":0,"residual_strength":.7})
    y=run(ctx,graph(a,b)).data.dataset
    np.testing.assert_array_equal(y.time,t)
    assert y.time.attrs["timezone"]=="UTC"
    fvalid=f.copy(deep=True);fvalid[VAR].values[1,2,2]=.05
    # Keep the exact live clipping step, and the tested query is still affected.
    fvalid[VAR].values[-1,-1,-1]=-.014
    changed=run(replace(ctx,sources=(EcoDataBundle(fvalid),ctx.sources[1])),graph(a,b)).data.dataset
    assert float((changed[VAR]-y[VAR]).values[1,2,2])==pytest.approx(.035)
    independent=coarse.copy(deep=True);independent[VAR].values+=.05
    other=run(replace(ctx,sources=(ctx.sources[0],EcoDataBundle(independent))),graph(a,b)).data.dataset
    np.testing.assert_allclose(other[VAR]-y[VAR],.015,atol=1e-10,rtol=0)
    wrong=coarse.assign_coords(time=coarse.time.values+np.timedelta64(2,"D"))
    wrong.time.attrs.update(coarse.time.attrs)
    with pytest.raises(ValueError,match="real UTC brackets"):
        run(replace(ctx,sources=(ctx.sources[0],EcoDataBundle(wrong))),graph(a,b))
    with pytest.raises(ValueError):
        run(replace(ctx,model_constraints={"unit":"1","nonnegative":False}),graph(a,b))
    netcdf(y,VAR)
