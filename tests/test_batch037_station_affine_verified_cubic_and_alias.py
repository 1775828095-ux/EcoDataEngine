"""Run exact original modeled daily inputs and independently measured earlier affine."""
import test_batch028_station_grid_cubic_gap as cubic
import test_batch030_semantic_and_raster_station as semantic


def test_cubic_native_same_scope_can_feed_earlier_affine_and_keeps_real_gauge(tmp_path,monkeypatch):
    monkeypatch.setattr(cubic,"B","fusion.station_grid_affine")
    cubic.test_true_cubic_gap_is_causal_and_earlier_site_is_independent(tmp_path)


def test_cubic_then_affine_refuses_wrong_native_station_or_protected_prior(tmp_path,monkeypatch):
    monkeypatch.setattr(cubic,"B","fusion.station_grid_affine")
    (tmp_path/"misled").mkdir()
    (tmp_path/"held").mkdir()
    cubic.test_rejects_altering_actual_grid_roles_or_bounded_scope(tmp_path/"misled","site","one verified native model centre")
    cubic.test_rejects_altering_actual_grid_roles_or_bounded_scope(tmp_path/"held","held","Missing checked earlier")


def test_semantic_alias_affine_runs_actual_whole_day_pair_existing_scanner(tmp_path,monkeypatch):
    monkeypatch.setattr(semantic,"SEMA","temporal.semantic")
    semantic.test_native_daily_routes_keep_raw_measured_values_and_actual_A_intervention(tmp_path,"sem",4.,6.44)
    semantic.test_no_retrospective_time_measurement_or_spatial_substitution(
        tmp_path,"sem","interval","contiguous complete")
