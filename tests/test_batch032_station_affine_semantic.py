"""Exact #086 station affine daily estimate→measured-and-model monthly depth."""
from io import BytesIO
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_workflow_station_grid_pairs import _write

A="fusion.station_grid_affine";B="temporal.semantic";v="precip"
def trial(path,move=0.,historical_shift=0.,bad=False,baseline=False):
    path.mkdir()
    grid=_write(path,"model.nc","model","2024-01-01",60)
    gauge=_write(path,"gauge.nc","gauge","2024-01-01",60,station=True,factor=1.4,holes=(9,38),
             role="observations",link="model")
    old=_write(path,"past-model.nc","model","2020-01-01",366,role="historical_simulation",link="model")
    hist=_write(path,"past-gauge.nc","gauge","2020-01-01",366,station=True,factor=1.87+historical_shift,
             role="training_reference",link="gauge")
    hist[v].values[:,0,0] += 1.2
    hist.attrs["ecodata_resource_provenance"]="measured";hist.to_netcdf(path/"past-gauge.nc")
    grid[v].values[9,1,1]+=move
    if bad:
        gauge=gauge.isel(time=[i for i in range(60) if i!=19]);gauge.to_netcdf(path/"gauge.nc")
    grid.to_netcdf(path/"model.nc")
    sc,_=Scanner().scan(path)
    ids={r["name"]:next(f"D{i}.F{j}" for j,z in enumerate(r["fields"],1) if z["name"]==v)
         for i,r in enumerate(sc["rows"],1)}
    checked={k:dict(variable_name=v) for k in ids.values()}
    protocol=make_field_workflow_protocol(sc,dict(fields=[ids["model.nc"],ids["gauge.nc"]]),
                                           dict(target_unit="mm",target_time_frequency="1MS"),checked)
    include_training_resources(sc,protocol,checked)
    nodes=[dict(id="station-estimate",algorithm=A,parents=[ids["model.nc"]],parameters=dict(sampling="bilinear")),
           dict(id="aggregate",algorithm=B,parents=["station-estimate"],parameters=dict(target_time_frequency="1MS"))]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="aggregate")),
                           dict(id="same-original-station-daily-to-monthly-total",field_workflow_protocol=protocol))
    verify(sc,[row])
    if bad or baseline:
        assert not row["field_trial_passed"]
        return dict(reason=row["field_trials"][-1]["failure"]["reason"],status="refused")
    assert row["field_trial_passed"],row["field_trials"]
    f=selected_result(sc,row)
    info,=f["original_report"]
    assert info["output_read_back"] and [z["algorithm"] for z in info["executed_graph"]["nodes"]]==[A,B]
    with xr.open_dataset(BytesIO(f["files"][0][1])) as got:
        day=gauge[v].values[:,0,0].copy()
        day[[9,38]]=grid[v].values[[9,38],1,1]*(1.87+historical_shift)+1.2
        expected=[day[:31].sum(),day[31:].sum()]
        actual=got[v].values[:,0,0].tolist()
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(got.station_grid_estimated_day_count.values[:,0,0],[1,1])
        np.testing.assert_array_equal(got.station_grid_retained_day_count.values[:,0,0],[30,28])
        np.testing.assert_array_equal(got.station_grid_filled_utc_day.values,
            pd.to_datetime(["2024-01-10","2024-02-08"]).values)
        np.testing.assert_array_equal(got.time_bounds,pd.to_datetime(["2024-01-01","2024-02-01","2024-02-01","2024-03-01"]).values.reshape(2,2))
        assert got.attrs["source_role"]=="mixed_observation_and_model_estimate" and got[v].attrs["units"]=="mm"
        return dict(A=A,B=B,actual_monthly_totals_mm=actual,verified_whole=True,netcdf=True,early_fit_untouched_current_gauge_labels=True,
            days_per_month=[31,29],measured_days=[30,28],estimated_days=[1,1],mixed_provenance_balanced=True)

def test_live_affine_then_semantic_monthly_uses_real_daily_utc_and_counts(tmp_path):
    p=trial(tmp_path/"actual")
    x=trial(tmp_path/"only-model",move=4.)
    h=trial(tmp_path/"only-earlier-station",historical_shift=.13)
    np.testing.assert_allclose(np.asarray(x["actual_monthly_totals_mm"])-p["actual_monthly_totals_mm"],[7.48,0.],rtol=0,atol=1e-9)
    assert np.all(np.asarray(h["actual_monthly_totals_mm"])>p["actual_monthly_totals_mm"])
    assert p["days_per_month"]==[31,29]


def test_station_affine_aggregation_cannot_guess_a_missing_day(tmp_path):
    assert "regular daily" in trial(tmp_path/"missing-day",bad=True)["reason"]


def test_saved_affine_fields_cannot_supply_live_station_lineage(tmp_path):
    import pytest
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.core.schemas import EcoDataBundle
    raw=_write(tmp_path,"fake.nc","station","2025-04-01",61,station=True)
    raw.attrs.update(fusion_method="station_grid_prior_affine")
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",model_constraints={"output_unit":"mm"},
                       parameters={"_station_monthly_ratio_resample":True})
    g=dict(nodes=[dict(id="b",algorithm=B,parents=["source:0"],parameters={"target_time_frequency":"1MS"})],output="b")
    with pytest.raises(ValueError,match="actual station-affine lineage"):
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,g,allow_method_replanning=False)
