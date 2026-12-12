"""Monthly rain provenance is derived from actually recovered UTC days."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import execute, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources

from test_workflow_station_grid_pairs import _write

V = "precip"
A = "fusion.station_grid_monthly_ratio"
B = "temporal.semantic_resample"


def test_native_monthly_station_output_integrates_exact_days_in_ordinary_frozen_desktop(tmp_path):
    grid = _write(tmp_path, "model.nc", "model", "2025-04-01", 61)
    gauge = _write(tmp_path, "gauge.nc", "gauge", "2025-04-01", 61, station=True, factor=1.4, holes=(16,),
                   role="observations", link="model")
    _write(tmp_path, "past-model.nc", "model", "2024-01-01", 366,
           role="historical_simulation", link="model")
    past = _write(tmp_path, "past-gauge.nc", "gauge", "2024-01-01", 366, station=True, factor=2.,
                  role="training_reference", link="gauge")
    past.attrs["ecodata_resource_provenance"] = "measured"
    past.to_netcdf(tmp_path / "past-gauge.nc")
    sc, _ = Scanner().scan(tmp_path)
    ids = {r["name"]: next(f"D{i}.F{j}" for j, f in enumerate(r["fields"], 1) if f["name"] == V)
           for i, r in enumerate(sc["rows"], 1)}
    checked = {v: dict(variable_name=V) for v in ids.values()}
    proto = make_field_workflow_protocol(sc, {"fields": [ids["model.nc"], ids["gauge.nc"]]},
                                       {"target_unit": "mm", "target_time_frequency": "1MS"}, checked)
    include_training_resources(sc, proto, checked)
    g = dict(nodes=[dict(id="a", algorithm=A, parents=[ids["model.nc"]], parameters={"sampling": "bilinear"}),
                    dict(id="b", algorithm=B, parents=["a"], parameters={"target_time_frequency": "1MS"})], output="b")
    opt = field_workflow_option(dict(graph=g), dict(id="direct-monthly-station-depth", field_workflow_protocol=proto))
    verify(sc, [opt])
    assert opt["field_trial_passed"], [t.get("failure", {}).get("reason") for t in opt["field_trials"]]
    frozen = next(t["public_executed_graph"] for t in opt["field_trials"] if t["status"] == "PASS")
    product, _, report = execute(sc, opt, full=True, frozen_graph=frozen)
    assert report["public_executed_graph"] == frozen
    with xr.open_dataset(BytesIO(product[1])) as out:
        expected = (gauge[V].values[:30, 0, 0][np.arange(30) != 16].sum()
                    + 2. * grid[V].isel(time=16, lat=0, lon=0).item())
        assert out[V].isel(time=0).item() == pytest.approx(expected)
        assert out[V].attrs["units"] == "mm" and "recovery_mask" not in out[V].attrs
        assert out.attrs["source_role"] == "mixed_observation_and_model_estimate"
        assert out.attrs.get("ecodata_resource_role") != "observations"
        assert out.station_grid_estimated_day_count.values.ravel().tolist() == [1, 0]
        assert out.station_grid_retained_day_count.values.ravel().tolist() == [29, 31]
        assert pd.Timestamp(out.station_grid_filled_utc_day.values[0]) == pd.Timestamp("2025-04-17")
        assert pd.Timestamp(out.time_bounds.values[-1, 1]) == pd.Timestamp("2025-06-01")


def test_saved_attrs_cannot_stand_in_for_actual_monthly_ratio_operation(tmp_path):
    ds = _write(tmp_path, "fake.nc", "station", "2025-04-01", 61, station=True)
    ds.attrs.update(fusion_method="station_grid_prior_monthly_ratio")
    c = AlgorithmContext((EcoDataBundle(ds),), V, "continuous", model_constraints={"output_unit": "mm"},
                         parameters={"_station_monthly_ratio_resample": True})
    g = dict(nodes=[dict(id="b", algorithm=B, parents=["source:0"], parameters={"target_time_frequency": "1MS"})], output="b")
    with pytest.raises(ValueError, match="actual monthly-ratio lineage"):
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(c, g, allow_method_replanning=False)
