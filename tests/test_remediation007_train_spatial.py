"""Exact real area, model centers, and same native four-center temperature samples."""
import json
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from test_batch021_history_output_directions import run,netcdf
from ecodata.desktop.pair_processing import artifact
from test_remediation002_spatial_quantile import fixture,setup,route
from test_remediation006_train_spatial import full as family,VAR
from test_remediation006_train_spatial import test_actual_desktop_prior_matching_uses_only_declared_geometry as desk

EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
SCALE="bias.xsdba_scaling"
AREA="spatial.regrid.conservative"
LEGACY="spatial.conservative"
CASES=[
 ("07-035","spatial.xarray_mean",EQM,"mean"),
 ("07-055",AREA,DQM,"area"),
 ("07-061","spatial.xarray_max",EQM,"max"),
 ("07-070","spatial.xarray_max",DQM,"max"),
 ("08-015","spatial.xarray_min",DQM,"min"),
 ("08-021",LEGACY,EQM,"area"),
 ("08-032","spatial.nearest",EQM,"nearest"),
 ("08-038",AREA,SCALE,"area"),
]


def data(mode,variant):
    # The measured station centres are native four-point tile support only
    # for these sample statistics, and separately surveyed target points
    # for nearest-neighbor estimates.
    if mode!="nearest":
        return family(mode,variant)
    (app,hist,m,held),g=fixture(mode,variant)
    return app,hist,m,held,g


@pytest.mark.parametrize("ident,a,b,mode",CASES)
@pytest.mark.parametrize("variant",[0,1])
def test_actual_two_seals_and_independent_measurements_drive_output(ident,a,b,mode,variant):
    app,hist,ref,_,g=data(mode,variant)
    c=setup(app,hist,ref,g)
    direct=run(c,route(a)).data.dataset
    outcome=run(c,route(a,b));out=outcome.data.dataset
    proof=outcome.report["resource_preparation"]["prior_graph_replay"]
    support=proof["verified_native_spatial_quantile"]
    assert proof["operations"]==[a] and proof["observed_source_id"]!=proof["historical_source_id"]
    assert support["actual_application_and_earlier_kernels_checked"]
    assert support["uses_unlabeled_application_distribution_for_adjustment"]==(b==DQM)
    assert not support["used_acceptance_labels_for_fitting"]
    assert out.attrs["bias_adjustment_applied"]==b and float(abs(out[VAR]-direct[VAR]).max())>.1
    if mode=="area":
        assert support["exact_actual_cell_footprint"] and support["actual_observed_area"]
        assert out[VAR].attrs["spatial_semantics"]=="cell_mean"
        for axis in ["lat_bnds","lon_bnds"]:np.testing.assert_array_equal(out[axis],ref[axis])
    elif mode=="nearest":
        assert support["centre_method"]=="nearest" and support["no_extrapolation"]
        assert support["independently_measured_at_exact_target_centres"] and not support["actual_observed_area"]
        assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    else:
        assert support["sample_statistic"]==mode and support["source_members_per_output"]==4
        assert out[VAR].attrs["spatial_statistic"]=="sample_"+mode and not support["actual_observed_area"]
        assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    app2=app.copy(deep=True);app2[VAR].values[8,:2,:2]+=.91
    ref2=ref.copy(deep=True);ref2[VAR].values[:]+=.42
    up=run(setup(app2,hist,ref,g),route(a,b)).data.dataset
    m=run(setup(app,hist,ref2,g),route(a,b)).data.dataset
    a_fx=float(abs(up[VAR]-out[VAR]).max());m_fx=float(abs(m[VAR]-out[VAR]).max())
    assert min(a_fx,m_fx)>.2
    netcdf(out,VAR)
    if mode=="area":
        file,_=artifact(out,"area-native-latitude-footprints.nc",VAR)
        with xr.open_dataset(BytesIO(file[1])) as result:
            for axis in ("lat_bnds","lon_bnds"):
                np.testing.assert_array_equal(result[axis],ref[axis])
    print(json.dumps(dict(case=ident,variant=variant,A_only_K=a_fx,earlier_independent_K=m_fx,
        support=mode,earlier_pairs=len(hist.time),application_days=len(app.time),readback=True,
        unlabeled_application_scope=support["uses_unlabeled_application_distribution_for_adjustment"])))


@pytest.mark.parametrize("ident,a,b,mode",CASES)
@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("wrong_footprint_type","actual declared spatial support"),
    ("shift","exact disjoint|centres"),("stale","pre-fitted state"),
    ("no_replay","actual same-operator earlier replay")])
def test_coordinate_or_metadata_relabel_cannot_bypass_scope(ident,a,b,mode,fault,reason):
    app,hist,ref,_,g=data(mode,0);more={}
    if fault=="held":ref.attrs["split"]="holdout"
    if fault=="wrong_footprint_type":ref[VAR].attrs["spatial_semantics"]="point" if mode=="area" else "cell_mean"
    if fault=="shift":ref=ref.assign_coords(lon=ref.lon+.005)
    if fault=="stale":more["fitted_state"]=xr.Dataset()
    with pytest.raises(ValueError,match=reason):
        run(setup(app,hist,ref,g,**more),route(a,b,replay=fault!="no_replay"))


@pytest.mark.parametrize("ident,a,b,mode",CASES)
def test_desktop_scans_exact_earlier_fit_resources(tmp_path,monkeypatch,ident,a,b,mode):
    # Reuse the ordinary scanner/Verify/Select/readback harness without
    # changing its graph, resource roles or assertions.
    import test_remediation006_train_spatial as harness
    monkeypatch.setattr(harness,"full",data)
    desk(tmp_path,ident,a,b,mode)
