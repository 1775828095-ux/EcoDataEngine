"""Exercise a confirmed three-source graph, not an injected alignment recipe."""
import io
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import discovery, recommendations, selected_processing
from ecodata.spatial.regridding import target_grid_spec
from test_seven_platform_fixes import _discover_all_pairs, _make_temp_grid


@pytest.mark.parametrize("trial_case", [False, True], ids=["recommended", "baseline-retained"])
def test_confirmed_three_grid_fusion_preserves_requested_geometry(tmp_path, trial_case):
    # Unequal native resolutions; the primary limits the common domain.
    sources = tmp_path / "sources"
    sources.mkdir()
    for i, (name, step, lat0, offset) in enumerate([
        ("a.nc", .25, 30.5, 0.), ("b.nc", .5, 30., .3), ("c.nc", .5, 30., -.2)
    ]):
        path = sources / name
        _make_temp_grid(path, lat=np.arange(lat0, 32.01, step),
                        lon=np.arange(110., 112.01, step), offset=offset)
        if trial_case:
            # Locally varying secondary biases on six dates challenge the
            # recommendation while still exercising the same target geometry.
            with xr.open_dataset(path) as handle:
                data = handle.load()
            data = data.assign_coords(time=pd.date_range("2024-06-01", periods=6, freq="D"))
            if i:
                yy, xx = np.meshgrid(data.lat, data.lon, indexing="ij")
                data["air_temperature"].values[:] += (.06 if i == 2 else .11) * np.cos(xx * 2) * np.sin(yy * 4)
            data.to_netcdf(path, engine="h5netcdf")
    spec = target_grid_spec(dict(crs="EPSG:4326", latitude_step=.2, longitude_step=.2, extent="intersection"))
    scan, summary, candidates, _ = _discover_all_pairs(sources, task_requirements={"target_grid": spec})
    summary = dict(summary, field_group_proposals=[["D1.F1", "D2.F1", "D3.F1"]])
    results, gated = discovery.check(scan, candidates, {"decisions": []}, summary)
    cid = next(r["candidate"] for r in results if r.get("status") == "通过" and len(r.get("fields", [])) == 3)
    task = gated[cid, "fusion"]
    assert task["target_grid"] == spec
    plan = recommendations.make_request(scan, summary, results, gated)
    protocol = next(t["graph_protocol"] for t in plan["tasks"] if t["candidate"] == cid)
    assert protocol["source_count"] == 3
    graph = dict(nodes=[
        dict(id="ab", algorithm="spatial.blend", parents=["source:0", "source:1"], parameters={"weight": .5}),
        dict(id="abc", algorithm="spatial.blend", parents=["ab", "source:2"], parameters={"weight": .5})
    ], output="abc")
    option = recommendations.validate_graph_option(dict(graph=graph), protocol)
    assert option["graph"] == graph
    folder = tmp_path / "result"
    result = selected_processing.run(scan, [(f"{cid}:fusion", dict(task, recipes=[], recommended_graphs=[option]))],
                                     folder, model_id="data_only")
    assert result["processing_completed"] and not result["failed_tasks"], result["failed_tasks"]

    search = next(iter(result["grid_searches"].values()))
    receipts = search["recommendation_validation"]
    receipt, = receipts
    assert receipt["status"] == "PASS" and receipt["recommendation"]["graph"] == graph
    evidence = folder / "group-1" / "method-1"
    transitions = json.loads((evidence / "transitions.json").read_text(encoding="utf8"))
    confirmed_key, = receipt["keys"]
    assert transitions[0]["parent"] == confirmed_key
    measured = json.loads((evidence / "candidate_results.json").read_text(encoding="utf8"))
    confirmed = next(r for r in measured if r["key"] == confirmed_key)
    assert confirmed["status"] == "PASS"
    assert set(confirmed["source_identities"]) == {"field:a.nc", "field:b.nc", "field:c.nc"}
    assert any([n["parameters"]["index"] for n in trace if n["operation"] == "spatial.source"] == [0, 1, 2]
               for trace in confirmed["traces"])

    report = json.loads((evidence / "summary.json").read_text(encoding="utf8"))
    # Do not substitute the graph proposed at the start for the delivered winner.
    default_key = report["delivered_graph"]["key"]
    trial_available = report["recommendation_review"]["candidate_trial_available"]
    if trial_case:
        assert report["delivery_status"] == "BASELINE_RETAINED"
        if trial_available:
            assert report["candidate_product"] and report["selected_graph"]["key"] != default_key
        else:
            families = report["selection_comparison"]["families"]
            assert families["SINGLE_SOURCE"]["metrics"]["objective"] <= families["MULTISOURCE"]["metrics"]["objective"]
            assert report["selected_graph"]["key"] == default_key and not report["candidate_product"]
    else:
        assert not trial_available

    products = [(name, raw) for name, raw in result["files"] if name.endswith("product-1.nc") or name.endswith("candidate-trial.nc")]
    assert any(name.endswith("product-1.nc") for name, _ in products)
    assert any(name.endswith("candidate-trial.nc") for name, _ in products) == trial_available
    for name, raw in products:
        with xr.open_dataset(io.BytesIO(raw), engine="h5netcdf") as ds:
            assert ds["air_temperature"].dims == ("time", "lat", "lon"), name
            assert ds["air_temperature"].attrs["spatial_semantics"] == "grid_estimate"
            assert ds.attrs["selected_graph"] == (report["selected_graph"]["key"] if name.endswith("candidate-trial.nc") else default_key)
            np.testing.assert_array_equal(ds.lat.values, 30.5 + .2 * (np.arange(7) + .5))
            np.testing.assert_array_equal(ds.lon.values, 110. + .2 * (np.arange(10) + .5))
