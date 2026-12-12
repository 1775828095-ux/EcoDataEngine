"""Live fixed station-ratio products can total true complete days without losing provenance."""

import pytest

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
import test_batch027_station_ratio_native_calendar as fixture
from test_workflow_station_grid_pairs import _write


def test_fixed_ratio_alias_real_frozen_desktop_complete_months(tmp_path,monkeypatch):
    monkeypatch.setattr(fixture,"A","fusion.station_grid_ratio")
    monkeypatch.setattr(fixture,"B","temporal.semantic")
    fixture.test_native_monthly_station_output_integrates_exact_days_in_ordinary_frozen_desktop(tmp_path)


def test_saved_fixed_ratio_is_not_a_live_consumable_calendar_receipt(tmp_path):
    var="precip"
    ds=_write(tmp_path,"fixed.nc","station","2025-04-01",61,station=True)
    ds.attrs.update(fusion_method="station_grid_prior_ratio")
    c=AlgorithmContext((EcoDataBundle(ds),),var,"continuous",model_constraints={"output_unit":"mm"},
                       parameters={"_station_monthly_ratio_resample":True})
    b=dict(id="b",algorithm="temporal.semantic",parents=["source:0"],parameters={"target_time_frequency":"1MS"})
    with pytest.raises(ValueError,match="actual fixed station-ratio lineage"):
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=[b],output="b"),
                                                                 allow_method_replanning=False)
