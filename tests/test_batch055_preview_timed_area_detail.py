"""Isolated B55 preflight for real timed area estimates and original measured anchors."""
from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup
from test_batch053_monthly_xclim_detail_native_area import bounded

def test_097_temporal_estimates_of_actual_regions_feed_only_matched_coarse_detail():
    c,d,clock=detail_setup()
    r=c.parameters["reconstruction"]
    native=d.isel(time=[0,2,4,5]).copy(deep=True)
    want=clock[[1,3,4]]
    p=bounded(c.sources[1].dataset.sel(time=want).copy(deep=True))
    p=p.assign_attrs(source_id="independent point-in-time native regional area model")
    p[VAR].values[:]+=.31
    f=bounded(r.fine.copy(deep=True))
    f=f.assign_attrs(source_id="independent earlier sparse native time anchors")
    coarse=bounded(r.coarse.copy(deep=True))
    new=Reconstruction(f,coarse,{**r.request,"target_times":want})
    c=replace(c,sources=(EcoDataBundle(native),EcoDataBundle(p)),parameters={
        **c.parameters,"reconstruction":new,"raster_target_times":[str(x) for x in want]})
    a=("linear","temporal.raster_linear",["source:0"],{})
    b=(A[0],A[1],[a[0],"source:1"],A[3])
    result=run(c,graph(a,b))
    z=result.data.dataset
    base=native[VAR].interp(time=want)
    np.testing.assert_allclose(z[VAR],new.project(.8*base.values+.2*p[VAR].values,new.coarse_values.values),rtol=0,atol=1e-10)
    assert backend_report(result,b[1])["actual_native_area_temporal_donors_retained"] is True
    assert z[VAR].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(z.time,want)
    for desc in ("left","right"):
        assert np.isin(z[f"linear_native_{desc}_utc"],native.time).all()
    edit=native.copy(deep=True);edit[VAR].values[0,2,2]+=1.9
    q=replace(c,sources=(EcoDataBundle(edit),c.sources[1]))
    dz=(run(q,graph(a,b)).data.dataset[VAR]-z[VAR]).values
    delta=float(abs(dz).max());assert delta>.45
    np.testing.assert_array_equal(dz[1:],0.)
    # Change only the genuinely separate coarse instrument on an actual
    # target instant, without changing either live modeled input or bounds.
    alternate_coarse=coarse.copy(deep=True)
    at=int(np.flatnonzero(alternate_coarse.time.values==want[1])[0])
    alternate_coarse[VAR].values[at,1,1]+=.31
    second_recipe=Reconstruction(f,alternate_coarse,new.request)
    b_only=run(replace(c,parameters={**c.parameters,"reconstruction":second_recipe}),graph(a,b)).data.dataset
    db=(b_only[VAR]-z[VAR]).values
    np.testing.assert_array_equal(db[[0,2]],0.)
    response_b=float(abs(db).max())
    assert response_b>.25
    np.testing.assert_allclose(second_recipe.aggregate(b_only[VAR]),second_recipe.coarse_values,atol=1e-9)
    for wrong in (native.assign_attrs(split="holdout"),
                  native.assign({VAR:native[VAR].assign_attrs(temporal_semantics="interval_mean")})):
        with pytest.raises(ValueError,match="genuine instantaneous"):
            run(replace(c,sources=(EcoDataBundle(wrong),c.sources[1])),graph(a,b))
    props=dict(c.parameters,raster_target_times=[str(clock[0]-np.timedelta64(3,"m"))])
    with pytest.raises(ValueError,match="bracketed by native model times"):
        run(replace(c,parameters=props),graph(a,b))
    invalid=r.coarse.copy(deep=True).assign_attrs(source_role="model_estimate")
    invalid=Reconstruction(f,bounded(invalid),new.request)
    with pytest.raises(ValueError,match="independent measured coarse"):
        run(replace(c,parameters={**c.parameters,"reconstruction":invalid}),graph(a,b))
    netcdf(z,VAR)
    log(case=97,actual_registered_route=True,A_only_K=delta,B_only_K=response_b,valid_model_times=len(want),actual_coarse_reference=True,NC=True)
