"""Population coverage, honest tree splits and the exact policy used on unseen rows."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.desktop import paired_risk
from ecodata.desktop.recommendations import recommend_regime_plan


@pytest.mark.parametrize("n", [11, 12, 45, 95, 800, 60_000])
def test_sparse_daily_rows_fill_two_leaf_minimum_when_possible(n):
    blocks = np.arange(n)
    budget = dr.resolve_scale_budget(n, blocks)
    mask = np.ones(n, dtype=bool)
    plan = dr.representative_rows(mask, blocks, budget, 3)
    sample = dr.discovery_pilot(plan, budget)
    assert len(set(sample)) >= min(n, 2 * budget.min_leaf_samples)
    assert len(sample) <= n


def test_anchors_do_not_replace_ordinary_days_or_count_twice():
    days = np.arange(1600)
    mask = days < 1000
    rain = np.zeros(len(days))
    rain[999] = 85.
    rain[1001] = 901.
    features = pd.DataFrame({"rain_level": rain})
    budget = dr.resolve_scale_budget(len(days), days)
    def plan():
        return dr.development_panel(mask, days, budget, 12, features, paired=True)
    rows, pilot, profile, mode = plan()
    assert mode == "equal_mass_intensity"
    assert len(set(rows)) == len(rows) and set(pilot) <= set(rows) <= set(days[mask])
    assert 999 in profile and 1001 not in profile and set(pilot) <= set(profile)
    assert 999 not in pilot
    features.loc[~mask, "rain_level"] = 1e8
    for old, again in zip((rows, pilot, profile), plan()[:3]):
        np.testing.assert_array_equal(old, again)


def test_undersized_tied_panel_gets_support_before_winner_test():
    days = np.arange(170)
    x = pd.DataFrame({"background": days % 3})
    split = dr.split_honest_blocks(days)
    initial = np.zeros(len(days), dtype=bool)
    initial[np.flatnonzero(split["discovery"])[:8]] = True
    proposals = dict(a=np.zeros(len(days)), b=np.ones(len(days)))
    summary = dr.run_dynamic_regime_workflow(x, proposals, proposals["a"], days,
        discovery_sample=initial, adaptive_sampling=True, independent_groups=True)
    assert summary["preflight_added_rows"] == 4
    assert summary["discovery_fit_rows"] >= 12
    assert summary["initial_partition"]["reason"] != "sklearn_insufficient_discovery_points"
    with pytest.raises(ValueError, match="Risk probes"):
        dr.run_dynamic_regime_workflow(x, proposals, proposals["a"], days,
            discovery_probes=np.flatnonzero(split["confirmation"]))


def test_multioutput_tree_finds_switch_hidden_by_equal_minimum_loss(monkeypatch):
    days = np.arange(200)
    feature = days % 2
    x = pd.DataFrame({"rain_level": feature})
    # Leave equal minimum loss, but put both challengers at a real local
    # disadvantage relative to the input on their non-specialist half.
    p = dict(base=np.full(len(days),7.), a=np.where(feature,10.,6.), b=np.where(feature,6.,10.))
    truth = np.full(len(days),10.)
    sealed = days >= 140
    def run():
        return recommend_regime_plan(x,p,truth,days,confirmation_mask=sealed,baseline_id="base",
            task_id="paired_fusion",review_unit="mm",refine_groups=True,fixed_strata=np.zeros(len(days)))
    monkeypatch.setattr(paired_risk, "propose", lambda *args: None)
    result = run()
    assert result["verdict"] == "DYNAMIC_VALIDATED"
    assert result["initial_partition"]["feature"] == "rain_level"
    assert result["discovery_fit_rows"] == result["split_blocks"]["discovery"]
    assert set(result["active_candidates_on_confirmation"]) == {"a","b"}
    assert result["batch_review"]["status"] == "checked"
    truth[sealed] = 0.
    changed = run()
    assert result["frozen_tree"] == changed["frozen_tree"]
    assert result["freeze_review"] == changed["freeze_review"]
    assert changed["verdict"] != "DYNAMIC_VALIDATED"


def test_uniform_fallback_uses_checked_comparator_and_vetoes_spikes():
    days = np.arange(40)
    x = pd.DataFrame({"feature": days})
    p = {"source": np.ones(40), "parent": np.ones(40)*1.2, "uniform": np.ones(40)*.4}
    root = dr.RegimeNode(node_id="a",candidate_id="parent")
    def freeze():
        return dr._guard_frozen_groups(root,x,p,np.zeros(40),days,days<20,days>=20,
            np.zeros(40,bool),"source","uniform",.2,dr.resolve_scale_budget(40,days),{})
    assert freeze()[0].candidate_id == "uniform"
    p["uniform"][20] = 2.
    node, audit = freeze()
    assert node.candidate_id == "source" and audit["reason"] == "uniform_risk"
    assert audit["uniform_review"]["validation"]["severe_blocks"] == 1


@pytest.mark.parametrize("tree_only", [True, False])
@pytest.mark.parametrize("trial", [False, True])
def test_station_archive_distinguishes_grouped_delivery_from_trial(tmp_path, monkeypatch, tree_only, trial):
    import io
    import json
    import xarray as xr
    from ecodata.algorithms import platform_search
    from ecodata.desktop import local_search

    clock = pd.date_range("2020-01-01", periods=260)
    # Two consecutive observations in each state prevent a perfect
    # alias between level and direction of change in development data.
    high = np.arange(len(clock)) % 4 >= 2
    if trial:  # two of three confirmation blocks have no difference
        high[-60:] = False
        high[-30] = True
    background = np.where(high, 10., 1.)
    secondary = np.where(high, 14., 3.)
    reference = np.where(high, secondary, background)
    frame = pd.DataFrame(dict(grid_time=clock, station="station", background=background,
                              observed=reference))
    variable = "precipitation"
    def write(name, data):
        root = tmp_path / "mutation" / "station-1"
        root.mkdir(parents=True, exist_ok=True)
        path = root / name
        ds = xr.Dataset({variable: ("time", data, {"units":"mm", "physical_variable":variable,
                                                 "temporal_semantics":"accumulation"})},
                        coords=dict(time=clock))
        ds.to_netcdf(path, engine="h5netcdf")
        return str(path)
    # Stand in only for upstream graph execution. From here the real local
    # grouping, audits, archive routing and two NetCDF readbacks must agree.
    station = dict(station="station", candidate_product=write("idw.nc",secondary),
                   product=write("application_input.nc",background),
                   paired_protocol=dict(train_times=clock[:60],test_times=clock[-60:]),
                   candidate_frozen_before_confirmation=True, best=dict(key="idw",quality=dict(status="PASS")))
    monkeypatch.setattr(platform_search, "submit_search", lambda *a, **kw: dict(stations=[station],status="PASS"))
    if tree_only:
        monkeypatch.setattr(paired_risk, "propose", lambda *a: None)
    request = dict(variable=variable, unit="mm", nonnegative=True, temporal_semantics="accumulation",
                   recommendation_isolation=dict(status="RESERVED"))
    case = local_search.run_paired(dict(rows=[dict(name=n, format="NetCDF") for n in ("a","b")]),
        "check", dict(unit="mm",recipes=[{}]),frame,request,tmp_path,None,[],source_indices=[0,1],
        include_native=False,persist_scores=False)
    files = dict(case["files"])
    report = json.loads(files["station-1-group-review.json"])
    assert report["rule_origin"] == ("local_observable_tree" if tree_only else "sliceline_discovery")
    assert report["verdict"] == "DYNAMIC_VALIDATED"
    with xr.open_dataset(io.BytesIO(files["station-1-product.nc"]), engine="h5netcdf") as ds:
        np.testing.assert_allclose(ds[variable],background if trial else reference)
    if trial:
        assert report["group_delivery_status"] == "TRIAL_AVAILABLE"
        with xr.open_dataset(io.BytesIO(files[report["trial_artifact"]]),engine="h5netcdf") as ds:
            assert ds.attrs["delivery_status"] == "TRIAL_ONLY"
            np.testing.assert_allclose(ds[variable],reference)
    else:
        assert station["delivery_status"] == "GROUP_POLICY_ACCEPTED"
        assert "station-1-group-trial.nc" not in files
