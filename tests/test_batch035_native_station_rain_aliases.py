"""Only already checked real daily station/UTC semantics are extended."""
import test_batch028_station_semantic_monthly as semantic
import test_batch028_station_raster_exact_mask as nearest
import test_batch030_semantic_and_raster_station as clipping


def test_semantic_alias_replays_each_complete_earlier_utc_month_before_station_monthly_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic,"A","temporal.semantic")
    semantic.test_actual_12_whole_utc_months_and_causal_model_half_day(tmp_path)
    semantic.test_partial_earlier_month_cannot_count_as_complete(tmp_path)


def test_station_affine_real_four_selected_utc_days_preserve_measurement_and_estimate_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(nearest,"A","fusion.station_grid_affine")
    nearest.test_actual_desktop_selects_four_bounded_station_days_and_recovery_mask(tmp_path)


def test_only_independent_native_model_clips_before_the_earlier_station_affine(tmp_path, monkeypatch):
    monkeypatch.setattr(clipping,"RATIO","fusion.station_grid_affine")
    clipping.test_native_daily_routes_keep_raw_measured_values_and_actual_A_intervention(tmp_path,"raster",6.25,6.72)
    clipping.test_no_retrospective_time_measurement_or_spatial_substitution(
        tmp_path,"raster","area","model-centre precipitation")
