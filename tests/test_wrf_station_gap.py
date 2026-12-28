from ecodata.desktop import service, wrf_station_gap as gap


def test_discovery_uses_fields_and_deduplicates_renamed_station_tables(tmp_path):
    from netCDF4 import Dataset
    from zipfile import ZipFile

    grid_path = tmp_path / "unfamiliar.nc"
    with Dataset(grid_path, "w") as grid:
        grid.analysis_time_utc = "2026-01-01T00:00:00Z"
        for name in ("T2", "HGT", "x", "y", "latitude", "longitude"):
            grid.createVariable(name, "f8")
    header = ",".join(sorted(gap.COLUMNS)) + "\n"
    package = tmp_path / "unseen.zip"
    with ZipFile(package, "w") as archive:
        archive.write(grid_path, arcname="other-grid.nc")
        archive.write(grid_path, arcname="repacked/same-grid.nc")
        archive.writestr("observed.csv", header)
        archive.writestr("observed-copy.csv", header)
        archive.writestr("unrelated.csv", "date,source\n")
    task = gap.discover({"path": package})
    assert task["grid"] == "other-grid.nc"
    assert task["stations"] in {"observed.csv", "observed-copy.csv"}
    with Dataset(grid_path, "a") as grid:
        grid.analysis_time_utc = "2026-01-02T00:00:00Z"
    with ZipFile(package, "a") as archive:
        archive.write(grid_path, arcname="different-grid.nc")
    assert gap.discover({"path":package}) is None


def test_unverified_local_limit_does_not_block_improving_candidate(monkeypatch):
    def uncited(*args, **kwargs):
        return {"max_block_mae_increase_k": .1, "source_url": "https://example.gov/rule"}

    monkeypatch.setattr(service, "send", uncited)
    policy = gap.resolve_policy(None, "fixture", False, None, [])
    assert policy["max_block_mae_increase_k"] is None
    assert policy["origin"] == "no_applicable_local_limit"

    def measured(mae, blocks):
        def metrics(value):
            return {"MAE": value, "RMSE": value, "Bias": 0., "count": 2}
        return {"metrics": metrics(mae), "blocks": {k: metrics(v) for k, v in blocks.items()}}

    candidate = measured(2., {"a": 1., "b": 3.})
    baseline = measured(2.5, {"a": 3., "b": 2.})
    result = gap.compare(candidate, baseline, policy)
    assert gap.qualified(result)
    assert not result["local_limit_applied"] and result["worst_block_mae_increase_k"] == 1.


def test_recommendation_catalogue_binds_complete_terrain_residual_recipe():
    available = (4, 8, 16)
    payload = [
        {"method": "wrf_height_residual", "parameters": {
            "neighbors": [4, 8], "power": 2, "lapse_k_per_km": 3.25, "strength": .75}},
        {"method": "wrf_height_residual", "parameters": {
            "neighbors": 40, "power": 2, "lapse_k_per_km": 3.25, "strength": .75}},
    ]
    offered = list(gap.proposals({"proposals": payload}, available))
    assert len(offered) == 2
    assert {dict(spec[1])["neighbors"] for spec, _ in offered} == {4, 8}
    assert set(entry["method"] for entry in gap.offered_catalogue(available)) == set(gap.CATALOG)


def test_station_gap_output_review_uses_task_scope(monkeypatch, tmp_path):
    from ecodata.desktop import issues, output_review, research_dispatch
    from ecodata.models.requirements import RequirementStore

    monkeypatch.setattr(research_dispatch, "assert_current", lambda scan: None)
    monkeypatch.setattr(research_dispatch, "Resources", lambda scan, file: None)

    def fill(scan, request, stage, *args, **kwargs):
        if request.get("missing"):
            raise ValueError("站点表缺字段：elevation_m")
        (stage / "holdout_predictions.csv").write_text("station,error\nA,1", encoding="utf-8")
        return {"status": "PUBLISHED_REPLAY_ONLY"}

    def unexpected_review(*args, **kwargs):
        raise AssertionError("站点补缺不应发送完整工程的线上复核请求")

    monkeypatch.setattr(gap, "run", fill)
    monkeypatch.setattr(service, "send", unexpected_review)
    task = dict(tool="wrf_station_gap", label="WRF 站点气温补缺", file=0, request={})
    result = research_dispatch.run({}, [task], tmp_path / "replay")
    profile = RequirementStore().get("wrf")
    stale_review = dict(verdict="needs_verification", missing_data=[],
                        missing_information=["需要核实静态地理数据 static_geography"])
    check = output_review.describe_output(result, profile)
    assert check["model"] == "wrf"
    assert check["task_scope"] == "wrf_station_gap"
    assert check["target_format"] == "CSV / JSON"
    assert check["requirements"] == []
    assert "原生" not in output_review.availability_text(check, stale_review)
    assert issues.output(result, stale_review) == []
    assert service.review_model_output(result, profile, mock=True) == (None, None)

    task["request"] = {"missing": True}
    blocked = research_dispatch.run({}, [task], tmp_path / "blocked")
    check = output_review.describe_output(blocked, profile)
    assert check["target_format"] == "JSON"
    assert "站点表缺字段：elevation_m" in output_review.availability_text(check)
    assert [issue["problem"] for issue in issues.output(blocked, stale_review)] == [
        "站点表缺字段：elevation_m"
    ]

    full = output_review.describe_output({"manifest": {"native_ready": False}}, profile)
    assert full["requirements"]
    assert output_review.review_request(full, [])["task_scope"] == "model_project"
    assert "原生文件、输入绑定和完整工程配置仍需核验" in output_review.availability_text(full)



def test_wrf_result_names_the_delivered_fusion_and_its_validation_scope():
    from ecodata.desktop import output_review

    fusion = dict(method="wrf_height_residual",
                  parameters=dict(neighbors=16, power=1, lapse_k_per_km=3.25, strength=1))
    baseline = dict(method="station_idw", parameters=dict(neighbors=8, power=2, lapse_k_per_km=6.5))
    data = dict(status="BATCH_RECOMMENDED", recommended=True, candidate=fusion,
                delivered_recipe=fusion, best_single=baseline,
                final_controls=[dict(**fusion, metrics=dict(MAE=2.012, RMSE=2.987, count=426)),
                                dict(**baseline, metrics=dict(MAE=2.265, RMSE=3.443, count=426))],
                final_review=dict(mae_gain_k=.253, worst_block_mae_increase_k=3.29),
                recommendation_rounds=[dict(proposed_candidates=[fusion])],
                recommendation_status="ONLINE_ATTEMPTED", policy=dict(max_block_mae_increase_k=None))
    row = dict(tool="wrf_station_gap", label="WRF 多站同时段气温补缺", outcome=data)
    card = output_review.station_gap_card(row, "CSV / JSON")
    summary, = output_review.selection_summaries([card], [], [])
    assert summary["selection_label"] == "本批推荐"
    assert "海拔订正＋邻站偏差订正" in summary["title"]
    assert "邻站数 16" in summary["parameters"] and "3.25 K/km" in summary["parameters"]
    assert summary["metrics"]["count"] == 426
    assert "DeepSeek 提名" in summary["reason"]
    assert "2.265 K" in summary["reason"] and "+3.290 K" in summary["reason"]

    data.update(status="HOLDOUT_REJECTED", recommended=False, delivered_recipe=baseline)
    rejected = output_review.station_gap_card(row, "CSV / JSON")
    assert not rejected["selected"] and not rejected["metrics"]
    assert "留出评分未达标" in rejected["reason"] and "实际输出采用站点反距离插值" in rejected["reason"]



def test_wrf_task_delegates_search_and_keeps_selected_graph(monkeypatch,tmp_path):
    import numpy as np
    import pandas as pd
    import xarray as xr
    from ecodata.algorithms import platform_search as api
    rows=pd.DataFrame(dict(station_id=['a','b'],time_offset_seconds=[0,0],latitude=[30,31],longitude=[110,111],elevation_m=[10,20]))
    inputs=object();request=dict(variable='temperature')
    monkeypatch.setattr(gap,'public_inputs',lambda *a:(inputs,request.copy(),rows,np.array(['training','gap']),dict(input_sha256=['g','s'])))
    seen=[]
    product=tmp_path/'public.nc'
    xr.Dataset(dict(temperature=(('time','point'),[[280.,281.]])),coords=dict(time=[0],point=['a','b'])).to_netcdf(product)
    def submit(items,q,evaluation,folder,**kwargs):
        assert items is inputs and evaluation is None
        seen.append(q)
        return dict(status='PASS',product=str(product))
    monkeypatch.setattr(api,'submit_search',submit)
    proposal=dict(id='selected',graph=dict(nodes=[],output='source:0'),scope=dict(variable='temperature'))
    report=gap.run({},dict(recommended_graphs=[proposal],input_sha256=['g','s']),tmp_path/'run')
    assert report['service']=='PlatformSearch'
    assert seen[0]['recommended_graphs']==[proposal] and seen[0]['recommendations_frozen']
    assert pd.read_csv(tmp_path/'run/station_gap_predictions.csv').filled_temperature_K.tolist()==[281.]
    import pytest
    with pytest.raises(ValueError,match='输入已改变'):
        gap.run({},dict(input_sha256=['changed','s']),tmp_path/'bad')
