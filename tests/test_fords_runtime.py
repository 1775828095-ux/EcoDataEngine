"""Offline source integrity checks for the pinned official ForDs backend."""
import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.fords import COMMIT, SOURCE_HASHES, UPSTREAM, source_verified


def installer():
    path = Path(__file__).resolve().parents[1] / "tools/setup_fords_runtime.py"
    spec = importlib.util.spec_from_file_location("setup_fords_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fords_verification_rejects_missing_malformed_or_altered_local_evidence(tmp_path):
    assert not source_verified(tmp_path)
    manifest = tmp_path / "source_evidence.json"
    manifest.write_text("invalid", encoding="utf-8")
    assert not source_verified(tmp_path)
    content = b"self-declared replacement"
    digest = hashlib.sha256(content).hexdigest()
    for name in SOURCE_HASHES:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    manifest.write_text(json.dumps({"commit": COMMIT, "files": [
        {"path": name, "sha256": digest} for name in SOURCE_HASHES]}), encoding="utf-8")
    assert not source_verified(tmp_path)
    with pytest.raises(ValueError, match="conflicting hash"):
        installer().install(tmp_path)
    assert (tmp_path / "offline/topo_factory.py").read_bytes() == content


def test_fords_verified_offline_reinstallation_and_tamper_detection(tmp_path, monkeypatch):
    if not source_verified():
        pytest.skip("licensed pinned optional ForDs source is not installed")
    setup = installer()
    monkeypatch.setattr(setup, "download", lambda name: (UPSTREAM / name).read_bytes())
    setup.install(tmp_path)
    assert source_verified(tmp_path)
    monkeypatch.setattr(setup, "download", lambda name: pytest.fail("re-downloaded verified source"))
    setup.install(tmp_path)
    (tmp_path / "LICENSE").write_bytes(b"changed")
    assert not source_verified(tmp_path)
    with pytest.raises(ValueError, match="differs from the pinned"):
        setup.install(tmp_path)

def test_fords_rejects_projected_xy_disguised_as_degrees_and_impossible_kelvin():
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.fords_temperature import ForDsTemperaturePlugin
    from ecodata.core.schemas import EcoDataBundle

    source = xr.Dataset(
        {"t": (("time", "lat", "lon"), np.full((1, 3, 3), 280.)),
         "elevation_coarse": (("lat", "lon"), np.arange(9.).reshape(3, 3))},
        coords={"time": [np.datetime64("2010-01-01")], "lat": [30., 31., 32.], "lon": [-119., -118., -117.]},
        attrs={"crs": "EPSG:3857"})
    source.t.attrs.update(units="K", standard_name="air_temperature")
    source.elevation_coarse.attrs["units"] = "m"
    target = source[["elevation_coarse"]].rename(elevation_coarse="elevation")
    context = AlgorithmContext((EcoDataBundle(source),), "t", "continuous", parameters={"target_grid": target})
    plugin = ForDsTemperaturePlugin()
    assert any("geographic CRS" in reason for reason in plugin.compatibility(context).reasons)
    target.attrs["crs"] = source.attrs["crs"] = "EPSG:4326"
    source.t.values[0, 1, 1] = -1.
    assert any("Kelvin" in reason for reason in plugin.compatibility(context).reasons)


def test_fords_pressure_refuses_untimed_temperature_broadcast_across_multiple_times():
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.fords import ForDsPressurePlugin
    from ecodata.core.schemas import EcoDataBundle

    source = xr.Dataset(
        {"p": (("time", "lat", "lon"), np.full((2, 2, 2), 90000.))},
        coords={"time": np.array(["2020-05-01", "2020-05-02"], dtype="datetime64[D]"),
                "lat": [0., 1.], "lon": [10., 11.]}, attrs={"crs": "EPSG:4326"})
    source.p.attrs.update(units="Pa", standard_name="surface_air_pressure")
    scalar_time = source.p.isel(time=0, drop=True)
    aux = xr.Dataset(attrs={"crs": "EPSG:4326"})
    for name in ("temperature", "temperature_reference", "elevation", "elevation_reference"):
        is_temp = name.startswith("temperature")
        aux[name] = xr.full_like(scalar_time, 280. if is_temp else 5.)
        aux[name].attrs = {"units": "K" if is_temp else "m"}
    context = AlgorithmContext((EcoDataBundle(source),), "p", "continuous", auxiliaries=(aux,))
    eligibility = ForDsPressurePlugin().compatibility(context)
    assert not eligibility.eligible
    assert sum("application times" in msg for msg in eligibility.reasons) == 2
