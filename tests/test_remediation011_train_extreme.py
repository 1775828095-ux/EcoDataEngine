"""Same-support native sample extrema and actual nearest model application."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from test_batch021_history_output_directions import run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_remediation002_spatial_quantile import setup,route,VAR
from test_remediation009_train_median_extreme import samples,policy,EXTREME
from test_remediation009_train_desktop import scan_graph
from test_remediation010_train_desktop import prep_long,check_result


OPS={"11-014":"spatial.xarray_max","11-019":"spatial.xarray_min","11-029":"spatial.nearest"}


def qualified(i,k):
    d,h,r,g=samples(k)
    if i=="11-029":
        g=g.assign_coords(lat=g.lat+.01,lon=g.lon-.013)
        # Independent synthetic sensors physically sited at target centres.
        # Generate each true observed temperature at its declared location,
        # rather than interpolate any native input or relabel an area mean.
        phase=np.arange(r.time.size)
        rng=np.random.default_rng(12+k)
        heat=.3+.8*np.sin(phase*.4)+.4*np.cos(phase*.17)
        for day in range(4,len(phase)-4,7):
            heat[day:day+4]+=np.array([.25,1.,.6,.17])*(6.+rng.weibull(1.5)*10.)
        ty,tx=np.meshgrid(g.lat.values,g.lon.values,indexing="ij")
        weather=286.1+heat[:,None,None]+.19*np.sin(ty*.7)+.16*np.cos(tx*.2)
        weather+=.026*np.maximum(weather-282.,0)**1.31+.08*np.sin(phase[:,None,None]*.13)
        r=xr.Dataset({VAR:((r[VAR].dims),weather,dict(r[VAR].attrs)),"time_bounds":r.time_bounds.variable},
                     coords=dict(time=r.time,lat=g.lat,lon=g.lon),attrs=r.attrs)
    # Same target geometry, time and units in each alternative. The individual
    # model hot donor and distinct earlier measurement changes are separate.
    return d,h,r,g


def fit(i,d,h,r,g,replay=True):
    return run(policy(setup(d,h,r,g)),route(OPS[i],EXTREME,replay=replay))


@pytest.mark.parametrize("i",OPS)
@pytest.mark.parametrize("k",[0,1])
def test_actual_earlier_extrema_or_nearest_drives_b(i,k):
    d,h,r,g=qualified(i,k)
    base=fit(i,d,h,r,g);out=base.data.dataset
    proof=base.report["resource_preparation"]["prior_graph_replay"]["verified_native_spatial_quantile"]
    assert proof["uses_unlabeled_application_distribution_for_adjustment"]
    assert proof["used_acceptance_labels_for_fitting"] is False and proof["actual_observed_area"] is False
    A0=run(setup(d,h,r,g),route(OPS[i])).data.dataset
    assert float(abs(A0[VAR]-out[VAR]).max())>.18
    t=int(A0[VAR].values[:,0,0].argmax())
    d2=d.copy(deep=True);r2=r.copy(deep=True)
    d2[VAR].values[t,:2,:2]+=1.83
    if i=="11-029":
        r2[VAR].values[:,0,0]+=.56
        assert proof["independently_measured_at_exact_target_centres"] and proof["centre_method"]=="nearest"
        assert backend_report(base,EXTREME)["verified_per_centre_nearest_estimate_tail"]
    else:
        r2[VAR].values[:,:2,:2]+=.56
        want="max" if i=="11-014" else "min"
        assert proof["sample_statistic"]==want and proof["source_members_per_output"]==4
        assert backend_report(base,EXTREME)["verified_per_centre_four_input_sample_tail"]==want
    x=(fit(i,d2,h,r,g).data.dataset[VAR]-out[VAR]).values
    y=(fit(i,d,h,r2,g).data.dataset[VAR]-out[VAR]).values
    assert abs(x[t,0,0])>.45 and np.max(abs(y[:,0,0]))>.22
    for arr in (x,y):
        np.testing.assert_allclose(arr[:,1,:],0,atol=1e-10,rtol=0)
        np.testing.assert_allclose(arr[:,0,1],0,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(out,VAR)
    print(json.dumps(dict(case=i,variant=k,A_only_K=float(abs(x[t,0,0])),earlier_B_K=float(np.max(abs(y[:,0,0]))),
            unaffected_other_centres=True,days=d.time.size,earlier=h.time.size,readback=True)))


@pytest.mark.parametrize("i",OPS)
@pytest.mark.parametrize("negative,why",[("held","split=train"),("coordinates","actual approved|exact disjoint"),
       ("no_replay","same-operator earlier replay"),("modeled","observ|measured|role")])
def test_wrong_extent_clock_or_forecasts_do_not_become_earlier_measurements(i,negative,why):
    d,h,r,g=qualified(i,0)
    if negative=="held":
        r.attrs["split"]="holdout"
    if negative=="coordinates":
        r=r.assign_coords(lat=r.lat+.005)
    if negative=="modeled":
        r.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        r[VAR].attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    with pytest.raises(ValueError,match=why):
        fit(i,d,h,r,g,negative!="no_replay")


@pytest.mark.parametrize("i",OPS)
def test_ordinary_desktop_automatically_matches_physical_geometry_and_distinct_records(tmp_path,i):
    d,h,r,g=qualified(i,1)
    d=prep_long(d,n=796)
    attach=g.assign(geometry=(("lat","lon"),np.ones((g.lat.size,g.lon.size)),{"units":"1"})).assign_attrs(
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,ecodata_resource_role="target_grid",
        ecodata_resource_provenance="geometry")
    graph=route(OPS[i],EXTREME)
    q=graph["nodes"][-1]["parameters"]
    q.update(cluster_thresh="290 K",nquantiles=10,q_thresh=.75,frac=.30,power=1.)
    q.pop("replay_training_prefix",None)
    files={"current.nc":(d,VAR),"earlier-actual.nc":(r,VAR),"earlier-model.nc":(h,VAR),"target.nc":(attach,"geometry")}
    scan,row=scan_graph(tmp_path,files,graph["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"historical_simulation","training_reference","target_grid"}
    selected=fit(i,d,h,r,g).data.dataset
    check_result(scan,row,VAR,selected,i,minimum=365)
