"""Exercise a confirmed three-source graph, not an injected alignment recipe."""
import io
import json

import numpy as np
import xarray as xr

from ecodata.desktop import discovery, recommendations, selected_processing
from ecodata.spatial.regridding import target_grid_spec
from test_seven_platform_fixes import _discover_all_pairs, _make_temp_grid


def test_confirmed_three_grid_fusion_preserves_requested_geometry(tmp_path):
    # Unequal native resolutions; the primary limits the common domain.
    sources = tmp_path / "sources"
    sources.mkdir()
    for name, step, lat0, offset in [
        ("a.nc", .25, 30.5, 0.), ("b.nc", .5, 30., .3), ("c.nc", .5, 30., -.2)
    ]:
        _make_temp_grid(sources / name, lat=np.arange(lat0, 32.01, step),
                        lon=np.arange(110., 112.01, step), offset=offset)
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
    assert any(r["status"] == "PASS" for r in receipts), receipts
    evidence = folder / "group-1" / "method-1"
    transitions = json.loads((evidence / "transitions.json").read_text(encoding="utf8"))
    assert any(t["parent"] in receipts[0]["keys"] for t in transitions)

    products = [(name, raw) for name, raw in result["files"] if name.endswith("product-1.nc") or name.endswith("candidate-trial.nc")]
    assert any(name.endswith("product-1.nc") for name, _ in products)
    for name, raw in products:
        with xr.open_dataset(io.BytesIO(raw), engine="h5netcdf") as ds:
            assert ds["air_temperature"].dims == ("time", "lat", "lon"), name
            np.testing.assert_array_equal(ds.lat.values, 30.5 + .2 * (np.arange(7) + .5))
            np.testing.assert_array_equal(ds.lon.values, 110. + .2 * (np.arange(10) + .5))
