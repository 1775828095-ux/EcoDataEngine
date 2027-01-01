"""Trace the submitted predictor through the final, actually used PM recipes."""
import pytest

from ecodata.algorithms import pm25_local as pm
from ecodata.desktop.i18n import english
from ecodata.desktop.output_review import cards, plan_name
from ecodata.desktop.result_summary import candidate_options, station_group_delivery


def report_for(state, *, key="idw", counts=None, recipes=None):
    return dict(candidate_graph_key=key, pm25_state=state,
                deployed_candidate_counts=counts or {pm.SPATIAL_CLIP: 10},
                group_optimization={"recipes": recipes or {}},
                confirmation_metrics=dict(RMSE=1., MAE=.8, count=60),
                reference_basis="held_out_station_measurements", verdict="UNIFORM_VALIDATED")


def test_card_and_export_trace_verified_idw_through_nested_clip_and_repair(tmp_path):
    state = dict(spatial_source="idw", verified_idw_source="idw",
                 repair_sources={"source_affine": [1., .2]})
    recipes = {"inner": dict(parents=[pm.SPATIAL_CLIP, pm.PREFIX+"source_affine"], weight=.5),
               "outer": dict(parents=["inner", pm.SPATIAL_CLIP], weight=.6)}
    report = report_for(state, counts={"outer": 60, "unused": 0}, recipes=recipes)
    product = tmp_path/"site.nc"
    product.touch()
    station = dict(best=dict(key="idw"), station="A", product=str(product),
                   delivery_status="GROUP_POLICY_ACCEPTED")
    delivery = station_group_delivery(report, station, product.name)
    assert delivery["steps"] == ["spatial.idw", pm.SPATIAL_CLIP, "source_affine",
                                 "pm10.robust", "spatial.blend"]
    assert delivery["family"] == "MULTISOURCE"
    station["group_delivery"] = delivery
    task = dict(task="C1: fusion", backend="station_grid",
                report=[dict(mutation_search=station, methods=["unused"])])
    result = dict(mode="selected_operations", original_report=[task])
    selected, = [row for row in cards(result, dict(source_formats=["NetCDF"],
                                                  target_format="NetCDF")) if row["selected"]]
    option, = candidate_options(result)
    assert selected["source_type"] == option["source_type"] == "融合"
    assert selected["steps"] == option["steps"] == delivery["steps"]
    assert "反距离权重插值" in option["title"] and "PM10 空间订正限幅" in option["title"]
    assert "PM2.5" not in option["title"]
    translated = english(option["title"])
    assert "IDW" in translated and "Bounded PM10 spatial adjustment" in translated


def test_clip_uses_real_method_even_if_an_id_is_misleading():
    report = report_for(dict(spatial_source="idw"))
    station = dict(best=dict(key="idw", source_family="SINGLE_SOURCE",
                             trace=[dict(operation="source"), dict(operation="units.harmonize")]))
    result = station_group_delivery(report, station, "site.nc")
    assert result["family"] == "SINGLE_SOURCE"
    assert result["steps"] == ["units.harmonize", pm.SPATIAL_CLIP]


def test_clip_resolves_frozen_graph_and_historical_calibration_not_unrelated_candidate():
    report = report_for(dict(spatial_source="graph"))
    report["candidate_graphs"] = {"graph": {"nodes": [{"algorithm": pm.RATIO}]}}
    result = station_group_delivery(report, dict(best=dict(key="idw", steps=["spatial.idw"])), "site.nc")
    assert result["steps"] == [pm.RATIO, pm.SPATIAL_CLIP]
    assert result["family"] == "MULTISOURCE"
    assert "历史实测比例订正" in plan_name(result["steps"])


@pytest.mark.parametrize("source", [None, "idw", pm.SPATIAL_CLIP, "loop"])
def test_missing_or_cyclic_spatial_binding_never_invents_idw(source):
    state = {} if source is None else dict(spatial_source=source)
    report = report_for(state, recipes={"loop": dict(parents=["loop", pm.SPATIAL_CLIP], weight=.5)})
    result = station_group_delivery(report, dict(best=dict(key="idw")), "site.nc")
    assert result["family"] is None
    assert "spatial.idw" not in result["steps"]
    assert result["steps"].count(pm.SPATIAL_CLIP) == 1
