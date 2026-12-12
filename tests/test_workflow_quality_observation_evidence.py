"""Explicit QA metadata conflicts cannot reach quality-aware weighting (Batch 4 #48)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle

from test_quality_aware_fusion import _case

EPOCH = pd.Timestamp("2025-08-21T13:10:00Z")
GRAPH = {"nodes": [
    {"id": "nearest", "algorithm": "spatial.nearest", "parents": ["source:0"], "parameters": {}},
    {"id": "quality", "algorithm": "fusion.quality_aware", "parents": ["nearest", "source:1"], "parameters": {}},
], "output": "quality"}


def example():
    base = _case()
    sources = tuple(EcoDataBundle(source.dataset.assign_coords(time=EPOCH.tz_localize(None).to_datetime64())
                         .assign_attrs(time_basis="UTC")) for source in base.sources)
    obs = base.observations.assign(time=EPOCH, unit="ug m-3")
    obs.attrs.update(crs="EPSG:4326", time_basis="UTC", quality_validation_scope="development_only")
    target = sources[0].dataset
    return replace(base, sources=sources, observations=obs, target_lat=tuple(target.lat.values),
                   target_lon=tuple(target.lon.values))


def execute(ctx):
    return execute_field_graph(GRAPH, platform_registry(), ctx)


def test_matching_declared_qa_evidence_reaches_weighting_and_strict_excludes_test_rows():
    ctx = example()
    out, trace = execute(ctx)
    assert [row["operation"] for row in trace if row["node"].startswith("n")] == [
                  "spatial.nearest", "fusion.quality_aware"]
    assert np.isfinite(out.pm25).all()
    assert trace[-1]["outputs"]["field"]["metadata"]["report"]["test_used_for_fitting_or_weighting"] is False
    strict = replace(ctx, parameters={"require_verified_quality_observations": True})
    with pytest.raises(ValueError, match="development-only fit/weight observations"):
        execute(strict)
    strict = replace(strict, observations=strict.observations.loc[strict.observations.split!="test"].copy())
    safe, reports = execute(strict)
    np.testing.assert_array_equal(out.pm25, safe.pm25)
    assert reports[-1]["outputs"]["field"]["metadata"]["report"]["test_fused_independent"] is None


@pytest.mark.parametrize("damage, message", [
    (lambda f: f.assign(time=f.time + pd.Timedelta(hours=1)), "QA observation timestamp conflicts"),
    (lambda f: f.assign(unit="mg m-3"), "QA observation units conflict"),
    (lambda f: f.assign(crs="EPSG:3857"), "QA observation CRS conflicts"),
])
def test_declared_conflict_from_validated_observation_table_fails_actual_registered_graph(damage, message):
    ctx = example()
    wrong = damage(ctx.observations)
    with pytest.raises(ValueError, match=message):
        execute(replace(ctx, observations=wrong))


def test_legacy_without_observation_metadata_is_not_relabelled_as_strict_evidence():
    ctx = example()
    bare = ctx.observations.drop(columns=["unit", "time"]).copy()
    bare.attrs.clear()
    execute(replace(ctx, observations=bare))
    strict = replace(ctx, observations=bare.loc[bare.split!="test"].copy(),
                     parameters={"require_verified_quality_observations": True})
    strict.observations.attrs["quality_validation_scope"] = "development_only"
    with pytest.raises(ValueError, match="QA observation units are not verified"):
        execute(strict)
