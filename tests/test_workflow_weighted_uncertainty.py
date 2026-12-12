"""Numeric regression cases for pair-matrix directions 49, 50 and 56."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle

WEIGHTED = "fusion.uncertainty_weighted"
DAILY = "reconstruction.daily_linear"
CUBIC = "raster_task.spatial.xarray_cubic"
RATIO = "bias.prior_series_ratio"


def graph(method):
    return {
        "nodes": [
            {"id": "actual", "algorithm": method, "parents": ["source:0"], "parameters": {}},
            {"id": "weighted", "algorithm": WEIGHTED, "parents": ["actual", "source:1"], "parameters": {}},
        ],
        "output": "weighted",
    }


def station(values, source_id, *, singleton=True, sigma=None):
    time = pd.date_range("2025-05-01", periods=len(values), freq="D").to_numpy(dtype="datetime64[ns]")
    dims = ("time", "lat", "lon") if singleton else ("time",)
    values = np.asarray(values, dtype=float)
    coordinates = dict(time=time, lat=[42.5], lon=[117.5]) if singleton else dict(time=time, lat=42.5, lon=117.5)
    ds = xr.Dataset(data_vars={
        "value": (dims, values.reshape((-1, 1, 1)) if singleton else values,
                  dict(units="mm/day", physical_variable="precipitation_amount", spatial_semantics="point",
                       temporal_semantics="accumulation", time_basis="UTC")),
        "time_bounds": (("time", "bounds"), np.column_stack((time, time + np.timedelta64(1, "D")))),
    }, coords=coordinates, attrs=dict(crs="EPSG:4326", source_id=source_id, station_id="station-12", time_basis="UTC"))
    ds.time.attrs["bounds"] = "time_bounds"
    if sigma is not None:
        ds["uncertainty"] = (dims, np.array(sigma).reshape(ds.value.shape),
                             {"units": "mm/day", "uncertainty_kind": "standard_deviation"})
    return ds


def grid(values, source_id, lat, lon):
    return xr.Dataset({"value": (("lat", "lon"), values, dict(
        units="1", physical_variable="aerosol_optical_depth", spatial_semantics="grid_estimate",
        temporal_semantics="instantaneous"))}, coords={"lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326", "source_id": source_id})


def sidecar(ds, producer, values, **attrs):
    attrs = {"ecodata_resource_role": "output_uncertainty",
             "ecodata_resource_for": ds.attrs["source_id"], "ecodata_resource_variable": "value",
             "ecodata_resource_provenance": "independent_calibration",
             "calibration_end": "2025-04-01", "uncertainty_for_algorithm": producer,
             **attrs}
    out = ds.rename({"value": "uncertainty"}).copy(deep=True)
    out.uncertainty.values = np.asarray(values).reshape(out.uncertainty.shape)
    out.uncertainty.attrs["uncertainty_kind"] = "standard_deviation"
    return out.assign_attrs({"source_id": "calibration-errors", **attrs})


def run(method, context, **kwargs):
    out, trace = execute_field_graph(graph(method), platform_registry(), context, **kwargs)
    assert trace[-1]["operation"] == WEIGHTED
    assert [row["operation"] for row in trace if row["operation"] in {method, WEIGHTED}] == [method, WEIGHTED]
    return out, trace[-1]["outputs"]["field"]["metadata"]["report"]


def truth(actual, peer, actual_sigma, peer_sigma):
    variances = np.array([np.asarray(actual_sigma)**2, np.asarray(peer_sigma)**2])
    return ((np.array([actual, peer]) / variances).sum(axis=0) / (1.0 / variances).sum(axis=0),
            np.sqrt(1.0 / (1.0 / variances).sum(axis=0)))


def independent_daily_error():
    # Four historical, independent residual replicates per valid-hour regime.
    # Their sample standard deviations, not a copied sigma/variance, drive the weights.
    return np.std([[-.5, -1., -.8], [.5, 2., 1.], [-1., -2., .3], [1., 1.5, -1.]], axis=0, ddof=1)


def daily_context(method=DAILY, *, earlier=True, sigma=None, **attrs):
    actual = station([1., np.nan, 5.] if method == DAILY else [1., 3., 5.], "source-A")
    peer = station([2., 8., 6.], "different-instrument", singleton=False, sigma=[1.5, 1.8, 1.6])
    calibration = sidecar(actual.drop_vars("uncertainty", errors="ignore").isel(lat=0, lon=0), method,
                          independent_daily_error() if sigma is None else sigma, **attrs)
    parameters = {"workflow_uncertainty_candidates": (calibration,)}
    if earlier:
        parameters["workflow_application_start"] = "2025-04-20"
    if method == RATIO:
        parameters["fitted_state"] = xr.Dataset({"mean_ratio": ((), 1.5)}, attrs={
            "calibration_source_id": actual.attrs["source_id"], "training_end": "2025-04-01"})
    return AlgorithmContext((EcoDataBundle(actual), EcoDataBundle(peer)), "value", "continuous", parameters=parameters)


def test_49_real_daily_linear_then_station_weighted_without_manufacturing_grid():
    context = daily_context()
    out, report = run(DAILY, context)
    expected, sigma = truth([1., 3., 5.], [2., 8., 6.], independent_daily_error(), [1.5, 1.8, 1.6])
    assert out.value.dims == ("time",)
    assert out.lat.ndim == out.lon.ndim == 0
    assert out.attrs["station_id"] == "station-12"
    assert out.uncertainty.attrs["units"] == "mm/day"
    np.testing.assert_allclose(out.value, expected)
    np.testing.assert_allclose(out.uncertainty, sigma)
    np.testing.assert_array_equal(out.time_bounds, context.sources[0].dataset.time_bounds)
    assert report["uncertainty_bindings"][0] == {
        "provenance": "independent_calibration", "source_id": "source-A", "algorithm": DAILY,
        "resource_id": "calibration-errors"}


def test_50_real_raster_task_cubic_with_sigma_propagated_on_exact_output_grid():
    lat = np.linspace(40, 45, 6)
    lon = np.linspace(112, 117, 6)
    tlat = np.linspace(40.2, 44.8, 8)
    tlon = np.linspace(112.2, 116.8, 7)
    f = lambda y, x: (.18 + .008 * (y[:, None] - 43)**2 + .004 * (x[None, :] - 115)**2)
    actual = grid(f(lat, lon), "coarse-input", lat, lon)
    peer_values = f(tlat, tlon) + .1
    peer = grid(peer_values, "another-instrument", tlat, tlon)
    peer_sigma = .03 + (tlat[:, None] - 40) * .003 + (tlon[None, :] - 112) * .001
    peer["uncertainty"] = (("lat", "lon"), peer_sigma, {"units": "1", "uncertainty_kind": "standard_deviation"})
    context = AlgorithmContext((EcoDataBundle(actual), EcoDataBundle(peer)), "value", "continuous",
                               target_lat=tuple(tlat), target_lon=tuple(tlon), model_constraints={"unit": "1"})
    # Propagate four uncertainty ensemble members through the exact same cubic
    # backend before binding output standard deviation on the target grid.
    plugin = platform_registry().get(CUBIC)
    ensemble = []
    for factor in (-1.2, -.4, .6, 1.4):
        perturbed = grid(actual.value.values + factor * (.018 + .002 * (lat[:, None] - 40)
                            + .003 * (lon[None, :] - 112)), "coarse-error-member", lat, lon)
        member = replace(context, sources=(EcoDataBundle(perturbed),))
        ensemble.append(plugin.run(member).data.dataset.value.values)
    actual_sigma = np.std(ensemble, axis=0, ddof=1)
    candidate = sidecar(grid(f(tlat, tlon), "coarse-input", tlat, tlon), CUBIC, actual_sigma,
                        ecodata_resource_provenance="propagated", uncertainty_method="sample std of propagated ensemble")
    out, report = run(CUBIC, replace(context, parameters={"workflow_uncertainty_candidates": (candidate,)}))
    values, expected_sigma = truth(f(tlat, tlon), peer_values, actual_sigma, peer_sigma)
    np.testing.assert_allclose(out.value, values, rtol=2e-5)
    np.testing.assert_allclose(out.uncertainty, expected_sigma, rtol=1e-12)
    assert report["uncertainty_bindings"][0]["algorithm"] == CUBIC
    assert report["uncertainty_bindings"][0]["provenance"] == "propagated"
    shifted = candidate.assign_coords(lon=candidate.lon + .01)
    with pytest.raises(ValueError, match="coordinate labels"):
        run(CUBIC, replace(context, parameters={"workflow_uncertainty_candidates": (shifted,)}))


def test_56_prior_ratio_must_consume_calibrated_output_and_its_own_sigma():
    context = daily_context(RATIO)
    out, report = run(RATIO, context)
    actual = context.sources[0].dataset
    expected, sigma = truth(1.5 * actual.value.values.ravel(), [2., 8., 6.], independent_daily_error(), [1.5, 1.8, 1.6])
    np.testing.assert_allclose(out.value, expected)
    np.testing.assert_allclose(out.uncertainty, sigma)
    assert report["uncertainty_bindings"][0]["algorithm"] == RATIO
    assert out.attrs["calibration_signature"] == "prior_series_ratio"
    stale = actual.copy(deep=True)
    stale["uncertainty"] = xr.full_like(stale.value, .1).assign_attrs(units="mm/day")
    context = replace(context, sources=(EcoDataBundle(stale), context.sources[1]),
                      parameters={**context.parameters, "workflow_uncertainty_candidates": ()})
    with pytest.raises(ValueError, match="Missing evidenced output uncertainty"):
        run(RATIO, context)


@pytest.mark.parametrize("mutate,pattern", [
    (lambda d: d.assign_attrs(ecodata_resource_for="other"), "Missing evidenced"),
    (lambda d: d.assign_attrs(uncertainty_for_algorithm="raw"), "Missing evidenced"),
    (lambda d: d.assign_attrs(calibration_end="2025-04-23"), "precede"),
    (lambda d: d.assign_attrs(station_id="other-station"), "different stations"),
    (lambda d: d.assign_coords(lat=float(d.lat) + .1), "coordinate labels"),
    (lambda d: d.isel(time=[0, 2]), "every output timestamp"),
    (lambda d: d.assign(uncertainty=d.uncertainty.assign_attrs(units="mm")), "单位换算"),
    (lambda d: d.assign(uncertainty=d.uncertainty.assign_attrs(uncertainty_kind="variance")), "standard_deviation"),
    (lambda d: d.assign_attrs(split="holdout"), "Held-out"),
    (lambda d: d.assign(time_bounds=d.time_bounds - np.timedelta64(8, "h")), "interval"),
    (lambda d: d.assign(uncertainty=d.uncertainty.where(d.time.dt.day != 2)), "Positive finite"),
])
def test_49_sidecar_matching_rejects_wrong_evidence_hard(mutate, pattern):
    context = daily_context()
    candidate, = context.parameters["workflow_uncertainty_candidates"]
    with pytest.raises(ValueError, match=pattern):
        run(DAILY, replace(context, parameters={**context.parameters, "workflow_uncertainty_candidates": (mutate(candidate),)}))


def test_49_does_not_silently_choose_duplicate_exact_sidecars():
    context = daily_context()
    candidate, = context.parameters["workflow_uncertainty_candidates"]
    with pytest.raises(ValueError, match="multiple exact matches"):
        run(DAILY, replace(context, parameters={**context.parameters,
            "workflow_uncertainty_candidates": (candidate, candidate.assign_attrs(source_id="other-calibration"))}))


def test_49_real_desktop_scan_automatically_binds_approved_netcdf_sidecar(tmp_path):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner

    index = np.arange(40, dtype=float)
    expected_daily = 2 + index / 10
    raw_daily = expected_daily.copy()
    raw_daily[2::4] = np.nan
    expected_peer = 3 + index / 12
    sigma_a, sigma_b = .8 + index / 70, 1.4 + index / 60
    daily_ds = station(raw_daily, "source-A")
    peer_ds = station(expected_peer, "different-instrument", singleton=False, sigma=sigma_b)
    uncertainty_ds = sidecar(daily_ds.isel(lat=0, lon=0), DAILY, sigma_a)
    named = {"daily.nc": daily_ds, "peer.nc": peer_ds, "sigma.nc": uncertainty_ds}
    for name, ds in named.items():
        ds.to_netcdf(tmp_path / name, encoding={key: {"units": "days since 2025-05-01"} for key in ("time", "time_bounds")})
    scan, _ = Scanner().scan(tmp_path)
    fields = {}
    for i, row in enumerate(scan["rows"], 1):
        if row["name"] in named:
            expected = "uncertainty" if row["name"] == "sigma.nc" else "value"
            j, = (j for j, data in enumerate(row["fields"], 1) if data["name"] == expected)
            fields[row["name"]] = f"D{i}.F{j}"
    public = graph(DAILY)
    public["nodes"][0]["parents"] = [fields["daily.nc"]]
    public["nodes"][1]["parents"] = ["actual", fields["peer.nc"]]
    protocol = make_field_workflow_protocol(scan, {"fields": list(fields.values())}, {}, {})
    assert protocol["binding_status"] == "bound", protocol
    sigma_binding, = (row for row in protocol["sources"] if row["field_id"] == fields["sigma.nc"])
    assert sigma_binding["binding_use"] == "supporting_resource_only"
    item = field_workflow_option({"graph": public}, {"id": "scanned-weighted", "field_workflow_protocol": protocol})
    assert item
    field_workflows.verify(scan, [item])
    assert item["field_trial_passed"], item["field_trials"]
    result = field_workflows.selected_result(scan, item)
    assert result["files"]
    path, payload = result["files"][0]
    from io import BytesIO
    with xr.open_dataset(BytesIO(payload)) as out:
        actual = (out.time.values - np.datetime64("2025-05-01")) / np.timedelta64(1, "D")
        assert sorted(actual) == list(index)
        values, sigma = truth(expected_daily, expected_peer, sigma_a, sigma_b)
        np.testing.assert_allclose(out.value, values)
        np.testing.assert_allclose(out.uncertainty, sigma)


def test_strict_sigma_converts_temperature_differences_without_absolute_offset():
    from ecodata.algorithms.plugins import WeightedFusionPlugin
    lat, lon = [42., 43.], [114., 115.]
    a = grid([[20., 23.], [18., 22.]], "calibrated-temp", lat, lon)
    b = grid([[293.15, 297.15], [290.15, 294.15]], "independent-temp", lat, lon)
    for ds, unit in [(a, "degC"), (b, "K")]:
        ds.value.attrs.update(units=unit, physical_variable="air_temperature")
    b["uncertainty"] = (("lat", "lon"), [[2., 1.], [1.6, 1.1]], {"units": "K"})
    sigma_c = np.asarray([[.6, 1.2], [1.5, .7]])
    candidate = sidecar(a, CUBIC, 1.8 * sigma_c, ecodata_resource_provenance="propagated",
                        uncertainty_method="propagated independent tester temperature calibration errors")
    candidate.uncertainty.attrs["units"] = "degF"
    context = AlgorithmContext((EcoDataBundle(a), EcoDataBundle(b)), "value", "continuous",
        parameters={"workflow_uncertainty_candidates": (candidate,),
                    "_workflow_weighted_parent_algorithms": (CUBIC, "raw")})
    plugin = WeightedFusionPlugin()
    assert plugin.compatibility(context).eligible
    out = plugin.run(context).data.dataset
    values, sigma = truth(a.value.values, b.value.values - 273.15, sigma_c, b.uncertainty.values)
    np.testing.assert_allclose(out.value, values)
    np.testing.assert_allclose(out.uncertainty, sigma)
    assert out.uncertainty.attrs["units"] == "degC"


def test_same_station_but_no_joint_information_is_not_a_completed_fusion():
    context = daily_context()
    peer = context.sources[1].dataset.copy(deep=True)
    peer.value.values[:] = np.nan
    with pytest.raises(ValueError, match="finite observations on shared physical support"):
        run(DAILY, replace(context, sources=(context.sources[0], EcoDataBundle(peer))))


@pytest.mark.parametrize("scaling", ["bias.xsdba_scaling", "bias.xsdba_dqm"])
def test_xsdba_cannot_reuse_uncertainty_from_before_multiplicative_correction(scaling):
    from ecodata.algorithms.dag import DAGError
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline

    var = "value"
    times = pd.date_range("2025-05-01", periods=26, freq="D")
    earlier = pd.date_range("2024-05-01", periods=len(times), freq="D")
    y, x = np.indices((2, 2))
    values = (.8 + .12*y + .1*x)[None] + .07*np.arange(len(times))[:,None,None]
    factor, left_sigma, peer_sigma = 1.6, .21, .39
    def field(a, times, source, sigma):
        out = xr.Dataset({var:(("time","lat","lon"),a,dict(units="mm",
                    physical_variable="liquid_water_equivalent",temporal_semantics="instantaneous",
                    spatial_semantics="cell_mean",time_basis="UTC",data_kind="continuous"))},
                    coords={"time":times,"lat":[42.,43.],"lon":[115.,116.]},
                    attrs=dict(source_id=source,crs="EPSG:4326",time_basis="UTC"))
        if sigma:
            out["uncertainty"]=xr.full_like(out[var],sigma).assign_attrs(units="mm",uncertainty_kind="standard_deviation")
        return out
    app=field(values,times,"scale-native",left_sigma)
    peer=field(values+.4,times,"independent-peer",peer_sigma)
    model=field(1.1*values,earlier,"scale-native",None)[var].assign_attrs(split="train")
    observed=(model*factor).assign_attrs(model.attrs)
    ctx=AlgorithmContext((EcoDataBundle(app),EcoDataBundle(peer)),var,"continuous",
                         parameters=dict(training_reference=observed,historical_simulation=model,
                                         calibration_source_id="scale-native",adjustment_kind="*"))
    request=graph(scaling)
    request["nodes"][0]["parameters"]={"adjustment_kind":"*"}
    if scaling == "bias.xsdba_dqm":
        request["nodes"][0]["parameters"]["nquantiles"] = 10
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    a_only = dict(nodes=request["nodes"][:1], output="actual")
    corrected = pipe.run_graph(ctx, a_only, auto_bridge=False, allow_method_replanning=False).data.dataset
    assert "uncertainty" not in corrected and corrected.attrs["bias_adjustment_applied"] == scaling
    np.testing.assert_allclose(corrected[var], values*factor, atol=1e-10)
    with pytest.raises(DAGError,match="Missing evidenced output uncertainty for " + scaling):
        pipe.run_graph(ctx,request,auto_bridge=False,allow_method_replanning=False)
    # An exact synthetic known-factor experiment: sigma is propagated with
    # independently defined uncertainty and the known true factor. A real
    # estimated factor needs its fitting uncertainty too.
    candidate=sidecar(app.drop_vars("uncertainty"),scaling,np.full(values.shape,left_sigma*factor),
                      ecodata_resource_provenance="propagated",uncertainty_method="known slope on independent sensor")
    scopes=replace(ctx,parameters={**ctx.parameters,"workflow_uncertainty_candidates":(candidate,)})
    result=pipe.run_graph(scopes,request,auto_bridge=False,allow_method_replanning=False)
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    expected,dev=truth(values*factor, values+.4, np.full(values.shape,left_sigma*factor), np.full(values.shape,peer_sigma))
    np.testing.assert_allclose(result.data.dataset[var],expected,atol=1e-10)
    np.testing.assert_allclose(result.data.dataset.uncertainty,dev,atol=1e-10)
    from io import BytesIO
    from ecodata.desktop.format_export import export_dataset_as

    payload, _, _ = export_dataset_as(result.data.dataset, "corrected_weighted", "NetCDF", var)
    with xr.open_dataset(BytesIO(payload)) as saved:
        xr.testing.assert_equal(saved, result.data.dataset)
    perturbed = app.copy(deep=True)
    perturbed[var].values[7,0,0] += .4
    context = replace(scopes,sources=(EcoDataBundle(perturbed),scopes.sources[1]))
    changed = pipe.run_graph(context,request,auto_bridge=False,allow_method_replanning=False).data.dataset
    assert float(abs(changed[var]-result.data.dataset[var]).max())>.05
