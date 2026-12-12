"""The semantic alias must use the same checked live station-month receipt."""
import test_batch027_station_ratio_native_calendar as reviewed


def test_exact_alias_preserves_same_utc_month_and_estimated_vs_measured_provenance(tmp_path,monkeypatch):
    monkeypatch.setattr(reviewed,"B","temporal.semantic")
    reviewed.test_native_monthly_station_output_integrates_exact_days_in_ordinary_frozen_desktop(tmp_path)


def test_alias_does_not_allow_saved_attrs_to_supply_real_station_operation(tmp_path,monkeypatch):
    monkeypatch.setattr(reviewed,"B","temporal.semantic")
    reviewed.test_saved_attrs_cannot_stand_in_for_actual_monthly_ratio_operation(tmp_path)
