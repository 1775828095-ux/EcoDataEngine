"""Spatial routing uses selection blocks only, then the original MODFLOW 6 gates."""
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import modflow6, modflow6_choices, modflow6_groups
from test_modflow6_fusion import EXAMPLES, K, inputs, run, save


def _field(*, smooth=True):
    # An auxiliary estimate is useful in the west but would introduce a
    # systematic error in the east. All three fields are synthetic.
    files = inputs("benchmark")
    a = files["aquifer.nc"].hk
    rows, cols = np.indices(a.shape)
    a.values[:] = 10. + (.5*cols + .2*rows if smooth else 0)
    for name in ("survey.nc", "additional.nc"):
        b = files[name].k
        donor = a.sel(y=b.y, x=b.x)
        b.values[:] = np.where(b.isnull(), np.nan, (donor.values + 1)*100)
    files["benchmark.nc"][K].values[:] = np.where(a.x <= a.x.median(), a.values + .6, a.values)
    return files


@pytest.mark.parametrize("case", ["benchmark", "fusion"])
def test_uniform_is_first_and_stops_before_partition(case, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a safe uniform graph must not trigger a tree")
    monkeypatch.setattr(modflow6_groups.regimes, "propose_honest_sklearn_tree", forbidden)
    _, _, row = run(EXAMPLES / (case + ".zip"))
    assert row["default"] == "fusion" and row["selected_origin"] == "registry"
    assert row["uniform_routing"]["reason"] == "uniform_first"
    assert not row["uniform_routing"]["launch_groups"]


def test_spatial_risk_uses_frozen_local_graph_in_default_and_export(tmp_path, monkeypatch):
    from flopy.mf6 import MFSimulation
    files = _field()
    scan, prepared, row = run(save(files, tmp_path / "regions.zip"))
    route = row["uniform_routing"]
    assert route["reason"] == "local_degradation" and route["launch_groups"]
    assert route["outcome"] == "selected_for_confirmation"
    assert route["discovery_blocks"] + route["validation_blocks"] == 16
    assert route["boundary"]["straddling_pairs"] > 0 and not route["boundary"]["excessive"]
    assert row["selected_origin"] == "spatial" and row["review"]["recommended"]
    assert row["default"] == "fusion" and row["changed_cells"] == 360
    assert row["overlap"] == row["review"]["confirmation_retries"] == 0
    assert row["confirmation"]["block_rmse"] < row["confirmation_baseline"]["block_rmse"]
    result = modflow6.execute(scan, prepared, lambda _: None)
    options = modflow6_choices.choices(result)
    assert options[0]["selected"] and "空间分组" in options[0]["title"]
    monkeypatch.setattr(modflow6_groups, "propose", lambda *args: pytest.fail("retrained on export"))
    path = tmp_path / "result.zip"
    modflow6_choices.export(scan, result, options[0]["key"], path, lambda _: None)
    expected = files["benchmark.nc"][K].values
    with ZipFile(path) as z:
        assert json.loads(z.read("selection.json"))["default_product_comparison"]["same_values"]
        data = xr.load_dataset(io.BytesIO(z.read("prepared_groundwater_grid.nc")), decode_times=False)
        np.testing.assert_allclose(data[K].values, expected)
        z.extractall(tmp_path / "native")
    gwf = MFSimulation.load(sim_ws=tmp_path / "native", verbosity_level=0).get_model()
    np.testing.assert_allclose(gwf.npf.k.array[0], expected[::-1], rtol=1e-7)


def test_confirmation_can_reject_but_not_change_local_graph(tmp_path):
    files = _field()
    _, _, before = run(save(files, tmp_path / "before.zip"))
    truth = files["benchmark.nc"][K].values
    r, c = np.indices(truth.shape)
    mask = (r + 2*c) % 3 == 1
    truth[mask] = files["aquifer.nc"].hk.values[mask]
    _, _, after = run(save(files, tmp_path / "after.zip"))
    assert before["selected_origin"] == "spatial"
    assert before["selected_graph"] == after["selected_graph"]
    assert before["uniform_routing"] == after["uniform_routing"]
    assert before["candidates"] == after["candidates"]
    assert before["default"] == "fusion" and after["default"] == "single"
    assert not after["review"]["recommended"]


def test_artificial_boundary_discontinuity_never_reaches_confirmation(tmp_path):
    _, _, row = run(save(_field(smooth=False), tmp_path / "flat.zip"))
    log = row["uniform_routing"]
    assert log["launch_groups"] and log["boundary"]["excessive"]
    assert log["outcome"] == "boundary_not_verified"
    assert row["selected_origin"] != "spatial"


def test_local_review_labels_cannot_change_discovery_comparator_or_provider_feedback(tmp_path, monkeypatch):
    captures, panels = [], []
    original = modflow6_groups.propose

    def inspect(xy, truth, support, baseline, *rest):
        blocks, discovery = modflow6_groups._partition(support, len(truth))
        assert not (set(blocks[discovery]) & set(blocks[~discovery]))
        panels.append((baseline, discovery))
        return original(xy, truth, support, baseline, *rest)

    def provider(message):
        if message["turn"] == 1:
            node = dict(id="a", algorithm="fusion.primary_weighted_mean",
                        parameters={"primary_index": 0, "primary_share": .6},
                        parents=["source:0", "source:1"])
            return dict(action="propose", graph=dict(nodes=[node], output="a"))
        captures.append(message["development_trials"])
        return dict(action="stop")

    monkeypatch.setattr(modflow6_groups, "propose", inspect)
    files = _field()
    _, _, before = run(save(files, tmp_path / "original.zip"), provider)
    truth = files["benchmark.nc"][K].values
    r, c = np.indices(truth.shape)
    selected = np.flatnonzero((r + 2*c) % 3 == 0)
    held = selected[~panels[0][1]]
    truth.flat[held] = files["aquifer.nc"].hk.values.flat[held] + 1.
    _, _, after = run(save(files, tmp_path / "altered.zip"), provider)
    assert before["comparison_source"] != after["comparison_source"]
    assert panels[0][0] == panels[1][0] == "primary"
    assert captures[0][0]["status"] == "PASS"
    assert captures[0] == captures[1]
    assert before["uniform_routing"]["risk"] == after["uniform_routing"]["risk"]


@pytest.mark.parametrize("case", ["benchmark", "layered-fusion", "mesh-fusion", "refined-fusion"])
def test_explicit_disable_skips_routing_without_disabling_uniform_review(case, monkeypatch):
    from ecodata.desktop.scan import Scanner
    scan, _ = Scanner().scan(str(EXAMPLES / (case + ".zip")), shallow=True)
    monkeypatch.setattr(modflow6_groups, "propose", lambda *args: pytest.fail("routing explicitly disabled"))
    prepared = modflow6.prepare(scan, lambda _: None, enable_dynamic_regime=False)
    rows = prepared[-2] if isinstance(prepared[-2], list) else prepared[-2]["fields"]
    assert rows and all(row["uniform_routing"]["reason"] == "disabled" for row in rows)
    assert all(row["default"] == "fusion" and row["review"]["recommended"] for row in rows)
