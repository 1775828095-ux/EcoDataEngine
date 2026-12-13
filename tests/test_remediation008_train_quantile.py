"""Scoped same-target ordinary cubic EQM and modern nearest QDM."""
import json
import numpy as np
import pytest
import xarray as xr

from test_batch021_history_output_directions import run,netcdf
from test_remediation002_spatial_quantile import setup,route,VAR
from test_remediation007_train_spatial import data as full
from test_remediation006_train_spatial import test_actual_desktop_prior_matching_uses_only_declared_geometry as desktop

CASES=[("08-060","spatial.xarray_cubic","bias.xsdba_eqm","cubic"),
       ("08-068","spatial.regrid.nearest","bias.xsdba_qdm","nearest")]

@pytest.mark.parametrize("i,a,b,mode",CASES)
@pytest.mark.parametrize("k",[0,1])
def test_two_actual_same_support_earlier_replays(i,a,b,mode,k):
    app,hist,ref,_,g=full(mode,k)
    c=setup(app,hist,ref,g)
    first=run(c,route(a)).data.dataset
    r=run(c,route(a,b));out=r.data.dataset
    p=r.report["resource_preparation"]["prior_graph_replay"]
    s=p["verified_native_spatial_quantile"]
    assert p["operations"]==[a] and p["historical_source_id"]!=p["observed_source_id"]
    assert not s["actual_observed_area"] and s["centre_method"]==mode and s["no_extrapolation"]
    assert s["actual_application_and_earlier_kernels_checked"] and s["independently_measured_at_exact_target_centres"]
    assert s["uses_unlabeled_application_distribution_for_adjustment"]==(b.endswith("_qdm"))
    assert not s["used_acceptance_labels_for_fitting"]
    if mode=="cubic":assert s["independent_direct_spline_max_error_K"]<.020
    assert out.attrs["bias_adjustment_applied"]==b and float(abs(out[VAR]-first[VAR]).max())>.2
    dx=app.copy(deep=True);dx[VAR].values[7,:2,:2]+=.91
    dm=ref.copy(deep=True);dm[VAR].values[:]+=.52
    x=run(setup(dx,hist,ref,g),route(a,b)).data.dataset
    m=run(setup(app,hist,dm,g),route(a,b)).data.dataset
    av=float(abs(x[VAR]-out[VAR]).max()); bv=float(abs(m[VAR]-out[VAR]).max())
    assert min(av,bv)>.2
    netcdf(out,VAR)
    print(json.dumps(dict(case=i,variant=k,A_only_K=av,B_independent_ratio_K=bv,earlier_days=len(hist.time),
                          app_days=len(app.time),centre_method=mode,readback=True)))

@pytest.mark.parametrize("i,a,b,mode",CASES)
@pytest.mark.parametrize("fault,reason",[
     ("held","exclusively split=train"),("area_as_point","actual declared spatial support"),
     ("shift","exact disjoint|centres"),("stale","pre-fitted state"),
     ("no_replay","actual same-operator earlier replay"),("reverse_days","identical actual training times")])
def test_nonidentical_support_refuses_fit(i,a,b,mode,fault,reason):
    app,h,ref,_,g=full(mode,0);kwargs={}
    if fault=="held":ref.attrs["split"]="holdout"
    if fault=="area_as_point":ref[VAR].attrs["spatial_semantics"]="cell_mean"
    if fault=="shift":ref=ref.assign_coords(lon=ref.lon+.003)
    if fault=="stale":kwargs["fitted_state"]=xr.Dataset()
    if fault=="reverse_days":
        from test_remediation003_train_temporal import shift_time
        ref=shift_time(ref,np.timedelta64(1,"D"))
    with pytest.raises(ValueError,match=reason):
        run(setup(app,h,ref,g,**kwargs),route(a,b,replay=fault!="no_replay"))

@pytest.mark.parametrize("i,a,b,mode",CASES)
def test_verified_ordinary_desktop_path(tmp_path,monkeypatch,i,a,b,mode):
    import test_remediation006_train_spatial as harness
    monkeypatch.setattr(harness,"full",full)
    desktop(tmp_path,i,a,b,mode)
