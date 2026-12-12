"""Run field-bound resource ports through the same Registry pipeline as desktop trials."""
import io
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from ecodata.io.structures import table_dataset


def write_field(tmp, name, dataset, variable):
    path = tmp / name
    dataset.to_netcdf(path)
    return dict(name=name, format="NetCDF", bytes=path.stat().st_size,
                ref=(path, None, None, None), fields=[{"name": variable}])


def trial(rows, algorithm, resources):
    bindings = [dict(id=f"source:{i}", field_id=f"D{i+1}.F1", variable=row["fields"][0]["name"])
                for i, row in enumerate(rows)]
    graph = dict(nodes=[dict(id="run", algorithm=algorithm, parents=["source:0"], parameters={})], output="run")
    return dict(field_bindings=bindings, graph=graph, scope={"variable": bindings[0]["variable"]},
                resource_bindings=resources)


def series(clock, values):
    return xr.Dataset({"v": ("time", np.array(values, dtype=float),
                             dict(units="K", physical_variable="air_temperature", spatial_semantics="point",
                                  temporal_semantics="instantaneous", data_kind="continuous"))},
                      coords={"time": clock}, attrs=dict(source_id="prototype-A", entity_id="station-A", time_basis="UTC"))


def test_real_aqmd_measurements_bind_and_drive_idw(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples" / "cmaq_case" / "input"
    with xr.open_dataset(root / "pm25_background.nc") as raw:
        grid = raw[["PM25"]].isel(time=0).load()
    stations = pd.read_csv(root / "pm25_station.csv")
    current = pd.to_datetime(stations.time).eq(pd.Timestamp(grid.time.item()))
    assert len(stations) > 2 and stations.agency.eq("South Coast AQMD").all()
    # Construct an explicit held row for this test; preserve all measured numerical values.
    stations["split"] = "train"
    stations.loc[~current, "split"] = "holdout"
    stations["variable"] = "PM25"
    ds = table_dataset(stations.rename(columns={"PM25": "value"}), crs="EPSG:4326")
    ds.attrs.update(ecodata_resource_role="observations", ecodata_resource_provenance="measured")
    rows = [write_field(tmp_path, "grid.nc", grid, "PM25"), write_field(tmp_path, "measured.nc", ds, "value")]
    trace = trial(rows, "fusion.idw", {"observations": "D2.F1"})
    artifact, _, report = execute({"rows": rows}, trace, full=True)
    with xr.open_dataset(io.BytesIO(artifact[1])) as product:
        assert np.isfinite(product.PM25).all() and product.PM25.shape == grid.PM25.shape
        train = stations.loc[stations.split.eq("train"), "PM25"]
        assert train.min() <= product.PM25.min() <= product.PM25.max() <= train.max()
    assert report["quality"] == "QUALITY_ACCEPTED"
    receipt = report["resources"]["observations"]
    assert receipt["records"] == len(train) and receipt["field_id"] == "D2.F1"


def test_real_local_catalogue_can_supply_history_and_run_calendar_reconstruction(tmp_path):
    # Generated test series exercise the original historical fitter; check its actual numerical result.
    times = pd.date_range("2020-01-01", periods=24*31, freq="h")
    history = series(times, 280 + times.hour.to_numpy()).assign_coords(lat=32.0, lon=110.0)
    history.attrs.update(crs="EPSG:4326", split="train",
                         ecodata_resource_role="training_reference", ecodata_resource_for="prototype-A",
                         ecodata_resource_variable="v", ecodata_resource_provenance="measured", source_id="thermometer")
    catalogue = tmp_path / "resources"
    catalogue.mkdir()
    history.to_netcdf(catalogue / "prior.nc")
    current = series(pd.date_range("2020-02-01", periods=4, freq="h"), [280, np.nan, 282, 283])
    current = current.assign_coords(lat=32.0, lon=110.0).assign_attrs(crs="EPSG:4326")
    rows = [write_field(tmp_path, "model.nc", current, "v")]
    artifact, _, report = execute({"rows": rows, "resource_catalog_directory": catalogue},
                                  trial(rows, "baseline.temporal_hour_median", {}), full=True)
    with xr.open_dataset(io.BytesIO(artifact[1])) as product:
        np.testing.assert_allclose(product.v.values, [280,281,282,283])
    assert report["resources"]["training_reference"]["method"] == "local_catalogue"
    assert report["resources"]["entity_history"]["records"] == len(times)


def test_auxiliary_field_is_bound_and_requires_compatible_crs(tmp_path):
    grid = xr.Dataset({"v": (("lat","lon"), np.ones((3,3)), dict(units="K", data_kind="continuous"))},
                      coords=dict(lat=[32.,33.,34.],lon=[110.,111.,112.]),attrs=dict(crs="EPSG:4326"))
    aux = grid.rename(v="altitude")
    aux.altitude.attrs.update(units="m", feature_role="covariate", temporal_semantics="static")
    rows = [write_field(tmp_path, "grid.nc", grid, "v"), write_field(tmp_path, "aux.nc", aux, "altitude")]
    entry = trial(rows, "quality.robust_spike_mask", {"auxiliary":"D2.F1"})
    def bind():
        with ExitStack() as stack:
            context, _, _ = bind_workflow_inputs({"rows": rows}, entry["field_bindings"], entry["graph"], stack,
                                                resources=entry["resource_bindings"], full=True)
            return context
    assert list(bind().auxiliaries[0].data_vars) == ["altitude"]
    rows[1] = write_field(tmp_path, "other.nc", aux.assign_attrs(crs="EPSG:3857"), "altitude")
    with pytest.raises(ValueError, match="Auxiliary CRS mismatch"):
        bind()


def test_history_cannot_overlap_original_application_or_come_from_predictions(tmp_path):
    application = series(pd.date_range("2020-02-01", periods=4, freq="h"), [280, np.nan, 282, 283])
    earlier = series(pd.date_range("2020-01-01", periods=3), [277,278,279])
    earlier.attrs.update(split="train", ecodata_resource_provenance="measured")
    rows = [write_field(tmp_path, "app.nc", application, "v"), write_field(tmp_path, "history.nc", earlier, "v")]
    # Application window starts in February but original task began in December.
    rows[0]["time_coverage"] = (pd.Timestamp("2019-12-01").timestamp(), pd.Timestamp("2020-02-10").timestamp(),
                                "axis_endpoints", "gregorian")
    entry = trial(rows, "baseline.temporal_hour_median", {"training_reference": "D2.F1"})
    with pytest.raises(ValueError, match="overlaps the original"):
        execute({"rows": rows}, entry, full=True)
    rows[1] = write_field(tmp_path,"derived.nc",earlier.assign_attrs(ecodata_resource_provenance="estimated"),"v")
    with pytest.raises(ValueError, match="measured provenance"):
        execute({"rows": rows}, entry, full=True)

def test_observed_coarse_reference_supports_real_projection(tmp_path):
    from ecodata.algorithms.raster_reconstruction_task import degradation
    fine = xr.Dataset({"v":(("lat","lon"),np.full((6,6),8.),dict(
        units="1",physical_variable="test_intensity",spatial_semantics="cell_mean",data_kind="continuous"))},
        coords=dict(lat=np.arange(6)*.01+32.,lon=np.arange(6)*.01+110.),attrs={"crs":"EPSG:4326"})
    coarse, operator = degradation(fine,3,"v")
    coarse["v"] = (("lat", "lon"), np.array([[8.3, 8.4, 8.5], [8.2, 8.3, 8.4], [8.1, 8.2, 8.3]]))
    coarse.v.attrs.update(fine.v.attrs)
    # Controlled numerical fixture with independent resource and explicit evidence.
    coarse.attrs.update(ecodata_resource_provenance="measured", ecodata_resource_role="coarse_reference")
    rows = [write_field(tmp_path,"grid.nc",fine,"v"), write_field(tmp_path,"obs.nc",coarse,"v")]
    entry = trial(rows,"raster_task.coarse_consistency",dict(target_grid="D1.F1",coarse_reference="D2.F1"))
    artifact, _, report = execute({"rows": rows}, entry, full=True)
    with xr.open_dataset(io.BytesIO(artifact[1])) as product:
        np.testing.assert_allclose(operator @ product.v.values.ravel(),coarse.v.values.ravel(),atol=1e-6)
    receipt = report["resources"]["degradation_operator"]
    assert receipt == dict(status="DERIVED", coarse_cells=9, target_cells=36)
    assert report["resources"]["coarse_reference"]["field_id"] == "D2.F1"


def test_task_resource_discovery_and_saved_state_execution(tmp_path):
    app = series(pd.date_range("2020-02-01",periods=4,freq="h"),[281,282,283,284])
    # Calculate the calibration factor from distinctly earlier samples for this regression.
    train = pd.DataFrame({"grid_time":pd.date_range("2019-12-20",periods=3),
                          "background":[250.,251.,252.], "observed":[250.5,251.502,252.504]})
    from ecodata.algorithms.paired_station_search import fitted_prior
    state = fitted_prior(train,source_id="prototype-A",station="station-A",unit="K")
    state.attrs.update(ecodata_resource_role="state", ecodata_resource_for="prototype-A",
                       ecodata_resource_variable="v", split="train")
    rows = [write_field(tmp_path,"model.nc",app,"v"), write_field(tmp_path,"fit.nc",state,"mean_ratio")]
    artifact, _, report = execute({"rows":rows},trial(rows,"bias.prior_series_ratio",{}),full=True)
    with xr.open_dataset(io.BytesIO(artifact[1])) as product:
        np.testing.assert_allclose(product.v,app.v * state.mean_ratio)
    assert report["resources"]["fitted_state"]["method"] == "declared_task_field"
    rows[1] = write_field(tmp_path,"future.nc",state.assign_attrs(training_end="2020-02-02"),"mean_ratio")
    with pytest.raises(ValueError,match="earlier training"):
        execute({"rows":rows},trial(rows,"bias.prior_series_ratio",{}),full=True)

def test_scanned_resource_roles_and_field_partitions_reach_recommendation(tmp_path):
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.recommendations import make_field_workflow_protocol
    dataset = series(pd.date_range("2020-01-01",periods=3),[278,279,280])
    dataset.attrs.update(ecodata_resource_role="training_reference",ecodata_resource_for="prototype-A",
                         ecodata_resource_variable="v",ecodata_resource_provenance="measured",split="train")
    dataset["held"] = dataset.v.assign_attrs(split="final_test")
    dataset.to_netcdf(tmp_path/"training.nc")
    scan, _ = Scanner().scan(tmp_path)
    ids = {f["name"]: f"D1.F{i}" for i,f in enumerate(scan["rows"][0]["fields"],1)}
    protocol = make_field_workflow_protocol(scan, {"fields":[ids["v"], ids["held"]]}, {}, {})
    assert protocol["sources"][0]["ecodata_resource_for"] == "prototype-A"
    assert protocol["sources"][0]["resource_role"] == "training_reference"
    assert not protocol["sources"][0].get("protected") and protocol["sources"][1]["protected"]


def test_per_record_holdouts_are_excluded_from_ordinary_field_inputs(tmp_path):
    from ecodata.desktop.workflow_inputs import _table_field
    frame = pd.DataFrame(dict(v=[1., 9999.],split=["train","test"]))
    assert _table_field(frame,{"name":"v"}).v.values.tolist() == [1.]
    app = series(pd.date_range("2020-01-01",periods=3),[278,9999,280])
    app["split"] = ("time",["train","holdout","train"])
    rows = [write_field(tmp_path,"current.nc",app,"v")]
    entry = trial(rows,"quality.robust_spike_mask",{})
    with ExitStack() as stack:
        context, _, _ = bind_workflow_inputs({"rows":rows},entry["field_bindings"],entry["graph"],stack,full=True)
        np.testing.assert_array_equal(context.sources[0].dataset.v.values,[278.,280.])
