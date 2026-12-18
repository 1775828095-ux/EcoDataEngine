"""End-to-end offline GWF checks. No live provider or external credentials needed."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.modflow6 import prepare, execute
from ecodata.desktop.scan import Scanner
from ecodata.desktop.service import ProviderAccountError, preview, bundle
from ecodata.algorithms.platform_search import platform_registry

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/modflow6"
K = "hydraulic_conductivity"


def inputs(case):
    with ZipFile(EXAMPLES / (case + ".zip")) as z:
        return {n: xr.load_dataset(io.BytesIO(z.read(n)), engine="scipy") for n in z.namelist()}


def save(files, path):
    with ZipFile(path, "w") as z:
        for n, ds in files.items():
            z.writestr(n, bytes(ds.to_netcdf(engine="scipy")))
    return path


def run(path, provider=None):
    scan, _ = Scanner().scan(str(path), shallow=True)
    result = prepare(scan, lambda _: None, provider=provider)
    return scan, result, result[-2]["fields"][0]


@pytest.mark.parametrize("case", ["fusion", "benchmark"])
def test_delivered_native_k_uses_verified_graph(case, tmp_path):
    from flopy.mf6 import MFSimulation
    files = inputs(case)
    a = files["aquifer.nc"].hk.values
    b = files["survey.nc"].k.fillna(files["additional.nc"].k).values / 100
    expect = np.where(np.isnan(a), b, a if case=="fusion" else .6*a + .4*b)
    scan, prepared, row = run(EXAMPLES / (case+".zip"))
    assert (row["pairs_before"], row["pairs_after"], row["original_gaps"]) == (342, 684, 36)
    assert row["supplements"][0]["added"] == 360 and row["overlap"] == 0
    assert row["review"]["recommended"] and row["default"] == "fusion"
    assert row["confirmation"]["block_rmse"] < row["confirmation_baseline"]["block_rmse"]
    assert row["changed_cells"] == (36 if case=="fusion" else 720)
    assert len(row["selected_graph"]["nodes"]) == (1 if case=="fusion" else 2)
    result = execute(scan, prepared, lambda _: None)
    with ZipFile(io.BytesIO(bundle(result))) as z:
        assert json.loads(z.read("modflow6_manifest.json"))["fusion_fields"] == [K]
        assert json.loads(z.read("modflow6_fusion.json"))["fields"][0]["default"] == "fusion"
        z.extractall(tmp_path)
    sim = MFSimulation.load(sim_ws=tmp_path, verbosity_level=0)
    np.testing.assert_allclose(sim.get_model().npf.k.array[0], expect[::-1], rtol=1e-7)


def test_full_catalog_rejection_feedback_and_recommendation():
    calls = []
    def provider(message):
        calls.append(message)
        assert len(message["algorithms"]) == len(platform_registry().specs()) > 100
        assert message["retained_samples"] and message["modflow6"]["frozen_positions_excluded"]
        assert b"aquifer.nc" not in preview(message).body
        if message["turn"] == 1:
            return dict(action="propose", graph=dict(nodes=[], output="source:0"))
        if message["turn"] == 2:
            assert message["development_trials"][0]["status"] == "REJECTED"
            step = dict(id="a", algorithm="fusion.series_missing_fallback",
                        parents=["source:0","source:1"], parameters={"primary_index":0})
            return dict(action="propose", graph=dict(nodes=[step], output="a"))
        return dict(action="stop")
    _, _, row = run(EXAMPLES / "fusion.zip", provider)
    assert len(calls) == 3 and row["selected_origin"] == "provider"
    assert [r["status"] for r in row["agent"]["trials"]] == ["REJECTED", "PASS"]
    assert row["default"] == "fusion"


def test_no_paid_retries_on_account_error():
    calls = []
    def unavailable(m):
        calls.append(m["turn"])
        raise ProviderAccountError(402, "HTTP 402")
    _, _, row = run(EXAMPLES / "fusion.zip", unavailable)
    assert calls == [1] and "402" in row["provider_error"]
    assert row["selected_origin"] == "registry" and row["default"] == "fusion"


def test_confirmation_perturbation_does_not_change_search(tmp_path, monkeypatch):
    # Hold the outbound mask constant for this paired test only. Otherwise
    # identical development rows receive different random perturbations.
    monkeypatch.setattr("ecodata.core.outbound_samples.randbelow", lambda n: n // 2)
    calls = []
    def stop(message):
        calls.append(json.dumps(message["retained_samples"], sort_keys=True))
        return dict(action="stop")
    files = inputs("benchmark")
    _, _, before = run(EXAMPLES / "benchmark.zip", stop)
    truth = files["benchmark.nc"][K].values
    r, c = np.indices(truth.shape)
    truth[(r + 2*c)%3 == 1] += .5
    _, _, after = run(save(files, tmp_path/"control.zip"), stop)
    assert calls[0] == calls[1] and before["candidates"] == after["candidates"]
    assert before["confirmation_sha256"] == after["confirmation_sha256"]
    assert before["default"] == "fusion" and after["default"] == "single"
    assert not after["review"]["recommended"]


@pytest.mark.parametrize("fault,reason", [
    ("crs", "crs"), ("source_id", "source_id"), ("shift", "单元中心"), ("split","用途"),
    ("duplicate","冲突"), ("boundary","边界"), ("period_id", "period_id"),
    ("unknown", "provenance"), ("zero", "非正"), ("ambiguous", "歧义"),
])
def test_unsafe_inputs_never_reach_provider(tmp_path, fault, reason):
    files = inputs("benchmark")
    b = files["survey.nc"]
    if fault=="shift":
        files["survey.nc"] = b.assign_coords(x=b.x+1)
    elif fault=="duplicate":
        files["additional.nc"] = b.assign_attrs(modflow_role="supplement").copy(deep=True)
        files["additional.nc"].k.values[0,0] += 1
    elif fault=="boundary":
        b["constant_head"] = files["aquifer.nc"].constant_head
    elif fault=="unknown":
        del files["benchmark.nc"].attrs["provenance"]
    elif fault=="zero":
        b.k.values[0,0] = 0
    elif fault=="ambiguous":
        b.attrs["modflow_role"] = "primary"
    else:
        b.attrs[fault] = dict(crs="EPSG:32619", source_id="map-A", split="holdout",
                              period_id="different")[fault]
    with pytest.raises(ValueError, match=reason):
        run(save(files, tmp_path/"bad.zip"), lambda _: pytest.fail("unsafe request"))
