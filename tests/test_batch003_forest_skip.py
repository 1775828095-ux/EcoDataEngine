"""Batch 3 #24: genuine independent training, but no made-up residual after A."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.raster_gap_prediction import GridGapRecovery, PriorGridForest
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner

A="reconstruction.grid_gap_linear"
B="reconstruction.prior_grid_forest"
V="fvc"

def scientific_case():
    earlier=pd.date_range("2024-06-01",periods=10)
    later=pd.date_range("2025-06-01",periods=14)
    times=earlier.append(later)
    lat=29.7+np.arange(8)*.01
    lon=118+np.arange(8)*.01
    axis=np.arange(8)
    l=(.6+.035*axis[None,:,None]+.025*axis[None,None,:]+.008*np.arange(len(times))[:,None,None])
    p=(3.+.18*axis[None,:,None]+.13*axis[None,None,:]+.07*np.arange(len(times))[:,None,None])
    truth=.12+.22*l+.018*p
    attrs=dict(units="1", physical_variable="fractional_vegetation_cover",data_kind="continuous",
               spatial_semantics="cell_mean", temporal_semantics="instantaneous", time_basis="UTC")
    ds=xr.Dataset({V:(("time","lat","lon"),truth[10:].copy(),attrs)},
                  coords=dict(lat=lat,lon=lon,time=later),attrs=dict(crs="EPSG:4326",source_id="application-grid-fvc",time_basis="UTC"))
    ds[V].values[1,4,4]=np.nan
    ds[V].values[3,0,0]=np.nan  # default A uses nearest boundary fallback here; B still has no residual
    training=np.full(truth.shape,np.nan);training[:10]=truth[:10]
    history=xr.Dataset(dict(
        lai=(("time","lat","lon"),l,dict(units="m2 m-2",feature_role="covariate")),
        rain=(("time","lat","lon"),p,dict(units="mm/day",feature_role="covariate")),
        training_target=(("time","lat","lon"),training,{**attrs,"split":"train"})),
        coords=dict(lat=lat,lon=lon,time=times), attrs=dict(crs="EPSG:4326",source_id="independent-retained-field-and-covariates",
                 source_role="earlier_measured_training_plus_application_covariates", training_end=str(earlier[-1].date()),time_basis="UTC"))
    ctx=AlgorithmContext((EcoDataBundle(ds),),V,"continuous",auxiliaries=(history,),
                         parameters=dict(grid_gap_recovery=True,grid_predictor_features=["lai","rain"]))
    return ctx,truth[10:]

def pair(ref="source:0"):
    return dict(nodes=[dict(id="a",algorithm=A,parents=[ref],parameters=dict(grid_gap_recovery=True)),
         dict(id="b",algorithm=B,parents=["a"],parameters=dict(grid_predictor_features=["lai","rain"]))],output="b")

def test_batches_grid_forest_has_real_prior_but_no_residual_after_A(tmp_path):
    ctx,truth=scientific_case()
    reg=platform_registry()
    source=ctx.sources[0].dataset[V].values
    miss=np.isnan(source)
    actual=GridGapRecovery("linear").run(ctx)
    first=actual.data.dataset
    assert actual.report["boundary_nearest_cells"]==1
    assert np.isfinite(first[V]).all()
    np.testing.assert_array_equal(first[V].values[~miss],source[~miss])
    # A and B both actually execute on their separate intended inputs.
    alternative=PriorGridForest().run(ctx)
    assert alternative.report["training_grid_samples"]==640
    np.testing.assert_array_equal(alternative.data.dataset[V].values[~miss],source[~miss])
    assert np.max(np.abs(alternative.data.dataset[V].values[miss]-truth[miss]))<.04
    assert "prior_grid_fit_signature" not in first.attrs
    poisoned=ctx.auxiliaries[0].copy(deep=True)
    poisoned.training_target.values[-1,0,0]=.5
    for archive,why in ((poisoned,"Future target"),(ctx.auxiliaries[0].assign_coords(lon=lambda ds:ds.lon+.01),"grid mismatch")):
        assert why in PriorGridForest().compatibility(replace(ctx,auxiliaries=(archive,))).reasons[0]
    # Nothing calls B's fitting code or fabricates extra gaps, even with the
    # checked independent training resource available.
    for candidate in (ctx,replace(ctx,auxiliaries=())):
        with pytest.raises(Exception) as err:
            UnifiedAlgorithmPipeline(reg).run_graph(candidate,pair(),auto_bridge=False)
        details=failure_feedback(err.value)
        assert details["category"]=="no_new_information",details
        assert details["retained_input"]==0
        assert details["no_operation"]["cells_to_reconstruct"]==0
    path=tmp_path/"actual-grid-A.nc"
    first.to_netcdf(path)
    with xr.open_dataset(path) as reopened: np.testing.assert_array_equal(first[V],reopened[V])

def test_real_desktop_reports_skip_without_fake_training(tmp_path):
    ctx,_=scientific_case()
    path=tmp_path/"application.nc"
    ctx.sources[0].dataset.to_netcdf(path)
    scan,_=Scanner().scan(tmp_path)
    j,= [j for j,field in enumerate(scan["rows"][0]["fields"],1) if field["name"]==V]
    ref=f"D1.F{j}"
    proto=make_field_workflow_protocol(scan,{"fields":[ref]},{},{})
    row=field_workflow_option(dict(graph=pair(ref)),dict(id="batch003-24",field_workflow_protocol=proto))
    field_workflows.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert row["execution_release"]["status"]=="no_operation_needed",row["field_trials"]
    assert "保留上游结果" in row["description"]
    assert row["field_trials"][-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
