"""The daily study's named SWAT+ profiles must work in a clean installation."""
import json

import pytest

from ecodata.algorithms import attribute_registry as registry
from ecodata.models import portrait_policy as policies


REGISTRY = "robit-daily-state-v1"
PROFILES = {"robit-swatplus-input-v1": "temporal",
            "robit-era5-multisource-swatplus-v1": "multisource"}


def test_no_prior_experiment_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "ROOT", tmp_path / "attributes")
    monkeypatch.setattr(policies, "ROOT", tmp_path / "policies")
    built_in = registry.load()
    attributes = registry.load(REGISTRY)
    assert attributes["parent_sha256"] == built_in["sha256"]
    assert attributes["attributes"][:-3] == built_in["attributes"]
    expected = ["missing_fraction", "negative_fraction", "expected_error"]
    extras = attributes["attributes"][-3:]
    assert [a["property"] for a in extras] == expected
    assert all(a["scoring_enabled"] and not a["hard_allowed"] for a in extras)
    for name, task in PROFILES.items():
        policy = policies.load(name)
        assert policy["model_id"] == "swat_plus" and policy["sensitivity"] is None
        scenario, = policy["scenarios"]
        assert (scenario["task"], scenario["field"]) == (task, "precipitation")
        assert [i["metric"] for i in scenario["issues"]] == expected
        for issue in scenario["issues"]:
            assert (issue["acceptable"], issue["bad"], issue["importance"]) == (0., 1., 1.)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module,name", [(registry, REGISTRY), (policies, next(iter(PROFILES)))])
def test_named_publication_has_priority_even_when_corrupt(tmp_path, monkeypatch, module, name):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    local = module.load(name)
    local.pop("sha256")
    local["evidence"] = "local publication"
    path = tmp_path / (name + ".json")
    path.write_text(json.dumps({"snapshot": local, "sha256": registry.digest(local)}), encoding="utf-8")
    assert module.load(name)["evidence"] == "local publication"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        module.load(name)
    with pytest.raises(FileNotFoundError):
        module.load("unknown-local-profile")


def test_explicit_training_history_never_admits_mixed_or_held_rows():
    import xarray as xr
    from ecodata.algorithms.resource_preparation import is_training_history

    data = xr.Dataset({"precipitation": ("time", [2., 4.])})
    assert not is_training_history(data, data.precipitation)
    data.attrs["split"] = "training"
    data.precipitation.attrs["split"] = "train"
    assert is_training_history(data, data.precipitation)
    data.precipitation.attrs["split"] = "validation"
    assert not is_training_history(data, data.precipitation)
    data.precipitation.attrs.clear()
    for label in ("validation", "test", "development", "", "application"):
        data["split"] = ("time", ["train", label])
        assert not is_training_history(data, data.precipitation)
    data["split"] = ("time", ["train", "training"])
    assert is_training_history(data, data.precipitation)
