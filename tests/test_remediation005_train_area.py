"""Legacy conservative weights carry a genuinely matching earlier QDM area."""
import pytest
import test_remediation004_train_spatial as witness

CASE=("05-079",witness.OLD_AREA,witness.QDM,"area")


@pytest.mark.parametrize("variant",[0,1])
def test_legacy_area_numeric(variant):
    witness.test_two_complete_alternatives_have_real_A_and_independent_reference_effects(*CASE,variant)


@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("mis_support","actual declared spatial support"),
    ("wrong_grid","exact disjoint 2x2"),("stale","pre-fitted state"),("no_replay","actual same-operator earlier replay")])
def test_legacy_area_guard(fault,reason):
    witness.test_wrong_support_or_held_are_never_used(*CASE,fault,reason)


def test_legacy_area_actual_footprint():
    witness.test_real_area_route_rejects_different_explicit_footprint(witness.OLD_AREA,witness.QDM)


def test_legacy_area_desktop(tmp_path):
    witness.test_ordinary_desktop_auto_binds_prior_on_given_graph_without_claiming_accuracy(tmp_path,*CASE)
