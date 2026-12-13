"""Pure mean-alignment has different behavior from EQM/QDM after projection."""
import pytest
import test_remediation006_train_projection as witness

CASE=("08-012","bias.xsdba_scaling")


@pytest.mark.parametrize("variant",[0,1])
def test_finite_station_weather_after_projection_is_used(variant):
    witness.test_actual_positive_rain_and_dry_boundary_effect(*CASE,variant)


@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("dry_measurement","do not clip independent observations"),
    ("wrong_location","support coordinates differ"),("cadence","explicit 24-hour UTC intervals"),
    ("unchecked","actual same-operator earlier replay|matching actual nonnegative projection"),
    ("precomputed","verified real earlier nonnegative projection"),("wrong_role","independent measured")])
def test_projection_scaling_never_consumes_unverified_fit(fault,reason):
    witness.test_projected_quantile_refuses_bad_fit_data(*CASE,fault,reason)


def test_real_desktop_scans_earlier_projected_scaling_fit(tmp_path):
    witness.test_desktop_given_graph_finds_early_pairs_and_locked_execution_product(tmp_path,*CASE)
