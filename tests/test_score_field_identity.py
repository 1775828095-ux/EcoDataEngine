"""Common labelled scoring: changing serialisation cannot change a physical sample."""
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import DatasetReference
from ecodata.engines.validation import ValidationEngine
from ecodata.evaluation.metrics import align_score_fields, fidelity_metrics
from ecodata.evaluation.p3_metrics import evaluate_downscaling
from ecodata.evaluation.quality_gates import ResultQualityGate


def test_scoring_services_share_observation_and_target_indexes():
    truth=xr.DataArray([[255,3],[11,23],[9,0]],dims=("time","station"),
        coords={"time":pd.date_range("2001-03-01",periods=3),"station":["a","b"],
                "lon":("station",[17.,22.]),"lat":("station",[44.,47.])},name="rain",
        attrs={"units":"mm"})
    predicted=truth.copy(data=np.maximum(0,truth.values.astype(int)-2).astype("uint8"))
    expected=float(np.sqrt(20/6))
    for dims in permutations(truth.dims):
        p=predicted.transpose(*dims).isel(time=slice(None,None,-1),station=[1,0])
        ds=p.to_dataset()
        assert fidelity_metrics(p,truth).rmse==pytest.approx(expected)
        assert ValidationEngine.skill(p,truth,independent=True)["RMSE"]==pytest.approx(expected)
        assert DatasetReference(truth,"rain")(ds)["RMSE"]==pytest.approx(expected)
        result=ResultQualityGate().validate(ds,ds,variable="rain",reference=truth,validation_role="validation")
        assert result["metrics"]["RMSE"]==pytest.approx(expected)
        assert result["accuracy_assessed"]


def test_no_broadcast_partial_scoring_or_coordinate_swaps():
    truth=xr.DataArray([1.,2.],dims="station",coords={"station":["a","b"],"lat":("station",[31.,36.])},name="pm")
    for bad in (truth.rename(station="cell"),truth.isel(station=[0]),truth.assign_coords(station=["a","a"]),
                truth.assign_coords(lat=("station",[36.,31.])),truth.assign_coords(station=["a","c"])):
        with pytest.raises(ValueError,match="mismatch"):
            align_score_fields(bad,truth)
        gated=ResultQualityGate().validate(bad.to_dataset(),bad.to_dataset(),variable="pm",reference=truth,validation_role="validation")
        assert gated["status"]=="BLOCK" and not gated["accuracy_assessed"] and not gated["metrics"]
    incomplete=truth.copy(data=[1.,np.nan])
    assert not ValidationEngine.skill(incomplete,truth,independent=True)["available"]
    with pytest.raises(ValueError,match="Incomplete"):
        fidelity_metrics(incomplete,truth)
    subset=truth.isel(station=[1])
    actual,expected=align_score_fields(truth,subset,allow_extra=True)
    xr.testing.assert_identical(actual,expected)
    for missing in (truth.assign_coords(station=["a",None]),truth.drop_vars("station")):
        for pred,ref in ((missing,truth),(truth,missing)):
            with pytest.raises(ValueError,match="mismatch"):
                align_score_fields(pred,ref)


def test_station_regions_and_numpy_score_kernels_use_a_fixed_cohort():
    from ecodata.algorithms.spatial_selection_protocol import blocked_validation,error_metrics,xskillscore_assessment
    from ecodata.desktop.recipe_trials import score
    sites=["east","west"]
    dates=pd.date_range("2016-01-01",periods=2)
    q=xr.DataArray([[0,0],[0,0]],dims=["time","station"],coords=dict(time=dates,station=sites)).astype("uint8")
    p=q.copy(data=np.array([[250,2],[5,255]],dtype="uint8"))
    r=p.transpose("station","time").isel(station=[1,0],time=[1,0])
    groups={"east":0,"west":1}
    fixed=blocked_validation(p,q,dates,sites,groups)
    alt=blocked_validation(r,q.transpose("station","time").isel(time=[1,0]),dates,sites,groups)
    assert [row["metrics"] for row in fixed["blocks"]]==[row["metrics"] for row in alt["blocks"]]
    expected=np.sqrt(np.mean(p.values.astype(float)**2))
    assert fixed["pooled"]["RMSE"]==pytest.approx(expected)
    assert xskillscore_assessment(r,q)["RMSE"]==pytest.approx(expected)
    measured,_=score(r,q,q,"observations",retained=np.array([0.,1.]))
    assert measured["candidate"]["RMSE"]==pytest.approx(expected)
    with pytest.raises(ValueError,match="shape"):
        error_metrics(np.array([[1.],[2.]]),np.array([1.,2.]))
    with pytest.raises(ValueError,match="nonmissing"):
        blocked_validation(p.values,q.values,[dates[0],pd.NaT],sites,groups)


def test_downscaling_station_peak_and_coarse_scores_use_named_axes():
    dims=("time","lat","lon")
    truth=xr.DataArray(np.arange(32,dtype=float).reshape(2,4,4),dims=dims,
        coords={"time":pd.date_range("2015-05-10",periods=2),"lat":[1.,2.,3.,4.],"lon":[8.,9.,10.,11.]})
    predicted=truth.copy(data=truth.values+1)
    coarse=truth.coarsen(lat=2,lon=2).mean()
    held=pd.DataFrame(dict(time=truth.time.values,grid_y_index=[2,1],grid_x_index=[1,3],value=[9.,23.]))
    for dp,dt,dc in zip(permutations(dims),reversed(list(permutations(dims))),permutations(dims)):
        result=evaluate_downscaling(predicted.transpose(*dp),truth.transpose(*dt),
            coarse.transpose(*dc).isel(lon=[1,0],time=[1,0]),held,2,1.)
        for metric in ("rmse","validation_rmse","coarse_consistency_mae"):assert result[metric]==pytest.approx(1.)
        assert result["peak_location_error_km"]==0.
    with pytest.raises(ValueError,match="cover"):
        evaluate_downscaling(predicted,truth,coarse.assign_coords(lon=coarse.lon+3),held,2,1.)
    with pytest.raises(ValueError,match="outside"):
        evaluate_downscaling(predicted,truth,coarse,held.assign(grid_y_index=-1),2,1.)
    incomplete_truth=truth.copy(deep=True)
    incomplete_truth.values[0,1,1]=np.nan
    false_peak=predicted.copy(deep=True)
    false_peak.values[0,1,1]=3000.
    assert evaluate_downscaling(false_peak,incomplete_truth,coarse,held,2,1.)["peak_location_error_km"]==0.


def test_reference_failure_is_scoped_to_its_variable():
    from ecodata.evaluation.self_check import PostConversionValidator
    data=xr.Dataset({"rain":("row",[1.,2.]),"pressure":("row",[995.,1001.])},coords={"row":[1,2]},
                    attrs={"structure":"table","row_dimension":"row"})
    data.rain.attrs["units"]="mm"
    data.pressure.attrs["units"]="hPa"
    reference=data.copy(deep=True)
    reference.pressure[:]=np.nan
    report=PostConversionValidator().validate(data,data,reference=reference)
    result=report.details["accuracy"]
    assert result["available"] and result["variables"]["rain"]["RMSE"]==0.
    assert not result["variables"]["pressure"]["available"] and "RMSE" not in result["variables"]["pressure"]


def test_station_self_check_and_cross_method_queue_cannot_hide_missing_points():
    from ecodata.desktop.station_grid import common_queue
    from ecodata.evaluation.self_check import PostConversionValidator
    clock=pd.date_range("2020-11-19",periods=2)
    field=xr.Dataset({"value":(("time","lat","lon"),np.full((1,2,2),11.),{"units":"mm"})},
                     coords={"time":clock[:1],"lat":[11.,12.],"lon":[32.,33.]})
    observations=pd.DataFrame(dict(station_id=["one","one"],latitude=[11.5,11.5],longitude=[32.5,32.5],
                      time=clock,unit="mm",value=[10.,12.],qc_flag="VALID",split="validation"))
    partial=PostConversionValidator._stations(field,observations)
    assert not partial["available"] and "RMSE" not in partial
    assert (partial["requested_samples"],partial["matched_samples"],partial["independent_station_count"])==(2,1,1)
    ready=PostConversionValidator._stations(field,pd.concat([observations.iloc[:1]]*2))
    assert ready["available"] and ready["matched_samples"]==1 and ready["RMSE"]==pytest.approx(1.)
    subset=observations.rename(columns=dict(station_id="station",value="observed")).assign(grid_time=clock)
    assert len(common_queue(dict(a=subset,b=subset.iloc[::-1]))[0]["a"])==2
    for other in (subset.assign(time=clock+pd.Timedelta(seconds=20)),subset.assign(latitude=12.)):
        with pytest.raises(ValueError,match="Different reference labels"):
            common_queue(dict(a=subset,b=other))


def test_station_input_quarantines_conflicts_and_missing_identity(tmp_path):
    from ecodata.desktop import station_grid
    clock=pd.date_range("2016-08-01",periods=3,freq="h")
    grid=tmp_path/"pressure.nc"
    xr.Dataset({"pressure":(("time","lat","lon"),np.full((3,2,2),1000.),{"units":"hPa"})},
               coords=dict(time=clock,lat=[10.,11.],lon=[11.,12.])).to_netcdf(grid)
    scan=dict(rows=[dict(ref=(grid,"",None,None),containers=[],name=grid.name,format="NetCDF",
                         bytes=grid.stat().st_size),dict(format="CSV")])
    task=dict(grid_index=0,table_index=1,grid_name="pressure",table_name="pressure",table_header="pressure",
        quantity="air_pressure",unit="hPa",obs_unit="hPa")
    obs=pd.DataFrame(dict(station_id=["a","a",None,"b","b","c"],time_utc=[clock[0]]*6,
        latitude=[10.5]*6,longitude=[11.5]*6,pressure=[1000.,1000.,1000.,995.,1007.,993.]))
    frame=station_grid.load(scan,task,table_data=obs)[station_grid.EXACT]
    assert set(frame.station)=={"a","c"} and frame.matched_observations.tolist()==[1,1]
    audit=frame.attrs["matching_audit"]
    assert (audit["identical_duplicate_rows"],audit["conflicting_station_time_rows"],audit["invalid_identity_or_measurement"])==(1,2,1)
