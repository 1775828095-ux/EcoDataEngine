import json,zipfile
from pathlib import Path
import pytest
import xarray as xr
from ecodata.desktop import recommendations
from ecodata.desktop.result_summary import ranked_candidates,candidate_options,export_evaluated_candidate
from ecodata.algorithms import platform_search as api
from test_spatial_relationship_fusion import fixture,BUDGET


def advised_row():
    task=dict(id='C1:fusion',context=dict(pair_details=[dict(id='D1.F1',variable_name='rain',physical_family='precipitation',unit='mm',grid_interval=dict(x=dict(step=.5,unit='degrees_east')))]),
        engineering_note='同物理量；执行前检查统计日界',allowed_recipes=[dict(id='R1',steps=['spatial.blend'],name='加权融合',description='两个来源')])
    return recommendations.validate(dict(recommendations=[dict(task='C1:fusion',recipe='R1',reason='两来源需要比较；尚不能保证更好')]),dict(tasks=[task]))[0]


@pytest.fixture
def completed(tmp_path):
    inputs,request,_=fixture()
    folder=tmp_path/'search'
    result=api.process_current_input(inputs,request,folder,budget=BUDGET,seed=11)
    rows=ranked_candidates(folder,result)
    display=dict(grid_searches=dict(task=dict(search_folder=str(folder),rankings=rows,evidence=result['selection_comparison'])))
    return folder,result,display


def test_explanation_separates_facts_unknown_and_advice():
    row=advised_row();text=recommendations.explanation_text(row)
    assert 'D1.F1' in text and 'mm' in text and '0.5' in text
    assert 'UNKNOWN' in text and '尚不能保证更好' in text
    assert row['explanation']['unknowns'] and '适用性建议' in text


def test_select_other_passed_candidate_generates_real_product_without_reselection(tmp_path,completed):
    folder,result,display=completed
    options=candidate_options(display)
    chosen=next(row for row in options if not row['selected'] and row['phase']=='mutation')
    original=(folder/'product.nc').read_bytes()
    destination=tmp_path/'choice.zip'
    export_evaluated_candidate(folder,chosen['key'],destination)
    with zipfile.ZipFile(destination) as archive:
        receipt=json.loads(archive.read('selection.json'))
        assert receipt['chosen_key']==chosen['key'] and receipt['selection']=='USER_SELECTED'
        assert receipt['deployment']['selection_performed'] is False
        assert receipt['native_writeback'] is False
        path=tmp_path/'product.nc';path.write_bytes(archive.read('selected-product.nc'))
        with xr.open_dataset(path) as ds:assert ds.temperature.notnull().all()
    assert (folder/'product.nc').read_bytes()==original
    assert json.loads((folder/'summary.json').read_text(encoding='utf8'))['best']['key']==result['best']['key']


def test_unmeasured_and_changed_input_cannot_be_exported(tmp_path,completed):
    folder,result,_=completed
    with pytest.raises(ValueError,match='评价记录'):export_evaluated_candidate(folder,'not-executed',tmp_path/'invalid.zip')
    index=json.loads((folder/'replay_inputs/index.json').read_text())
    path=folder/'replay_inputs'/index[0]['path'];path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='指纹'):export_evaluated_candidate(folder,result['best']['key'],tmp_path/'changed.zip')
    assert not (tmp_path/'changed.zip').exists()
    inputs=[api.SearchInput(r['filename'],r['role'],(folder/'replay_inputs'/r['path']).read_bytes(),r.get('metadata')) for r in index]
    with pytest.raises(ValueError,match='changed inputs'):
        api.execute_evaluated_candidate(inputs,folder,result['best']['key'],tmp_path/'deployment')


def test_explanation_toggle_and_candidate_choice_are_real_widgets(tmp_path,completed,monkeypatch):
    import os
    os.environ['QT_QPA_PLATFORM']='offscreen'
    from PySide6.QtWidgets import QApplication,QPlainTextEdit,QPushButton
    from ecodata.desktop.__main__ import Window
    app=QApplication.instance() or QApplication([])
    row = advised_row()
    row['final_verified_recommendation'] = True
    window=Window();window.render_recommendations(dict(mode='界面功能测试',recommendations=[row]))
    evidence=next(w for w in window.findChildren(QPlainTextEdit) if w.accessibleName()=='数据依据与推荐边界')
    toggle=next(w for w in window.findChildren(QPushButton) if w.text()=='展开数据依据与检查前提')
    assert evidence.isHidden();toggle.click();assert not evidence.isHidden()
    _,_,display=completed;window.set_candidate_options(display)
    assert window.candidate_export.isEnabled() and window.candidate_select.count()>1
    for i in range(window.candidate_select.count()):
        row=window.candidate_select.itemData(i)
        selected=' · 默认交付' if row['selected'] else ''
        assert window.candidate_select.itemText(i)==(
            f"第 {row['rank']} 名 · {row['title']} · {row['source_type']} · RMSE {row['metrics']['RMSE']:.4g}{selected}")
    window.candidate_select.setCurrentIndex(1)
    assert 'MAE' in window.candidate_note.text() and '样本' in window.candidate_note.text()
    window.set_candidate_options(None);assert not window.candidate_export.isEnabled()
    window.batch_timer.stop();window.close();app.processEvents()


def test_page_export_handler_uses_actual_user_choice(tmp_path,completed,monkeypatch):
    import os
    os.environ['QT_QPA_PLATFORM']='offscreen'
    from PySide6.QtWidgets import QApplication,QFileDialog
    from ecodata.desktop.__main__ import Window
    from ecodata.desktop.file_agent import scan_index
    app=QApplication.instance() or QApplication([])
    source=tmp_path/'user-source.txt';source.write_text('read-only input fixture')
    window=Window();window.scan,_=scan_index(source)
    _,_,display=completed;window.result=display;window.set_candidate_options(display)
    window.candidate_select.setCurrentIndex(1)
    chosen=window.candidate_select.currentData()['key'];destination=tmp_path/'user-choice.zip'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,**k:(str(destination),'ZIP'))
    monkeypatch.setattr(window,'work',lambda fn,callback:callback(fn(lambda _:None)))
    window.export_candidate_now()
    with zipfile.ZipFile(destination) as archive:assert json.loads(archive.read('selection.json'))['chosen_key']==chosen
    assert source.read_text()=='read-only input fixture'
    window.batch_timer.stop();window.close();app.processEvents()


def test_result_cards_and_alternative_export_use_actual_algorithm_and_sources(tmp_path, completed):
    from ecodata.desktop.output_review import cards, selection_summaries
    from ecodata.desktop.result_summary import export_station_candidate

    _, _, display = completed
    check = dict(source_formats=["NetCDF", "CSV"], target_format="NetCDF", conversion_reason="")
    items = cards(display, check)
    assert {row["source_type"] for row in items} == {"单源", "融合"}
    summaries = selection_summaries(items, [], [], result=display)
    assert any(row.get("source_type") in {"单源", "融合"} for row in summaries)

    baseline, fusion = tmp_path / "baseline.nc", tmp_path / "fusion.nc"
    xr.Dataset({"temperature": ("time", [280., 281.])}, coords={"time": [0, 1]}).to_netcdf(baseline)
    xr.Dataset({"temperature": ("time", [282., 283.])}, coords={"time": [0, 1]}).to_netcdf(fusion)
    score = dict(RMSE=1.0, MAE=.5, denominator=2)
    trace = [dict(operation="source"), dict(operation="resource.state"),
             dict(operation="bias.prior_series_affine")]
    run = dict(station="ABE", paired_protocol={"source": "observations"}, product=str(baseline),
               candidate_product=str(fusion), independent_evaluation=score,
               recommendation_review=dict(status="TRIAL_AVAILABLE", recommended=False),
               best=dict(key="trial", quality=dict(status="PASS"), metrics=score, trace=trace))
    display["original_report"] = [dict(task="C1:fusion", report=[dict(mutation_search=run)])]
    chosen = next(row for row in candidate_options(display) if row.get("product"))
    assert not chosen["selected"] and chosen["source_type"] == "融合"
    assert chosen["title"] == "历史实测线性偏差订正"
    with zipfile.ZipFile(export_station_candidate(chosen, tmp_path / "selected.zip")) as archive:
        assert archive.read("selected-product.nc") == fusion.read_bytes()
        assert json.loads(archive.read("selection.json"))["chosen_key"] == "trial"
    run["recommendation_review"]["status"] = "QUALITY_FAILED"
    assert not any(row.get("product") for row in candidate_options(display))


def test_shared_registry_algorithms_can_be_recommended_without_adding_execution_steps():
    from ecodata.algorithms.platform_search import platform_registry

    catalogue = recommendations.shared_algorithm_catalogue()
    assert {spec.id for spec in platform_registry().specs()} <= catalogue.keys()
    assert catalogue["spatial.blend"]["input_ports"]
    ids = ["fusion.series_missing_fallback", "reconstruction.prior_grid_forest"]
    assert all(algorithm in catalogue for algorithm in ids)
    summary = dict(shared_algorithm_catalogue=catalogue,
                   tasks=[dict(id="C1:fusion", context={}, allowed_recipes=[])])
    reply = dict(recommendations=[dict(task="C1:fusion", recipe="registry_advice",
                                      algorithms=ids, reason="比较补缺方法")])
    row, = recommendations.validate(reply, summary)
    assert row["catalogue_algorithms"] == ids
    assert row["advisory_only"] and row["steps"] == []
@pytest.mark.parametrize("stratified", [False, True])
def test_final_recommendation_sends_only_verified_recipes_and_aggregate_counts(monkeypatch, stratified):
    import json
    from ecodata.desktop import recommendations, service

    task = "C1:fusion"
    approved = dict(id="R1", name="已核验", description="对齐、补齐、融合", steps=["spatial.blend"])
    rejected = dict(approved, id="R2", description="rejected-private-evidence")
    plan = dict(target_model={"id": "data_only"}, tasks=[dict(id=task, operation="fusion",
                context={"raw": "original-private-evidence"}, allowed_recipes=[approved, rejected])])
    audit = dict(inspected=77, failed=3, allowed_failures=5)
    if stratified:
        audit["strata"] = [dict(label="partition-private-evidence")]
    accepted = dict(task=task, id="R1", execution_release={"status": "released"}, local_holdout_review=[dict(
        basis="joint_recipe_acceptance_passed", sampled_scores="holdout-private-evidence",
        acceptance_sampling=audit)])
    blocked = dict(task=task, id="R2", execution_release={"status": "failed"})

    def send(request, digest, mock, **options):
        assert request.digest == digest
        summary = json.loads(request.summary)
        wire = json.loads(request.body)["messages"][1]["content"]
        assert all(secret not in wire for secret in (
            "original-private-evidence", "holdout-private-evidence", "rejected-private-evidence",
            "partition-private-evidence"))
        wire_task = json.loads(wire)["tasks"][0]
        assert [item["id"] for item in wire_task["verified_results"]] == ["R1"]
        assert "allowed_recipes" not in wire_task
        expected = "通过本地正式分层回检" if stratified else "验收 77 组"
        assert expected in wire_task["verified_results"][0]["description"]
        raw = dict(recommendations=[dict(task=task, recipe="R2"), dict(task=task, recipe="R1", reason="已通过")])
        return dict(recommendations=recommendations.validate(raw, summary))

    monkeypatch.setattr(service, "send", send)
    receipt = recommendations.finalize_recipes(plan, [accepted, blocked], mock=False, api_key="synthetic", progress=None)
    assert receipt["status"] == "COMPLETED" and accepted["final_recommendation_origin"] == "deepseek"
    assert not blocked.get("final_verified_recommendation")
def test_engineering_fusion_obligation_keeps_a_complete_pending_plan(tmp_path):
    from ecodata.desktop import discovery, recommendations, release_gate
    from ecodata.desktop.scan import inventory

    pair = dict(id="C1", fields=["D1.F1", "D2.F1"], possible_actions=["fusion"],
                unit_check={"status": "equivalent"})
    approved = dict(candidates=[pair], target_model={"id": "swat_plus"},
                    engineering_documents=[dict(text="工程要求两份日降水产品进行融合。", source_ids=["D1", "D2"])])
    direct = [dict(candidate="C1", action="direct")]
    assert discovery.workflow_proposals(direct, approved)[-1]["action"] == "fusion"
    rejected = [dict(candidate="C1", action="fusion", status="条件不足", reason="缺少共同 UTC 日")]
    scan = dict(path=tmp_path, signature=tuple(inventory(tmp_path)), rows=[])
    plan = recommendations.make_request(scan, approved, rejected, {}, include_samples=False)
    row, = recommendations.validate({"recommendations": []}, plan)
    assert all(label in row["description"] for label in ("对齐", "补齐", "融合"))
    assert "共同 UTC 日" in row["reason"] and not release_gate.allowed(row)
    unbound = recommendations.make_request(scan, dict(approved, candidates=[]), [], {}, include_samples=False)
    provisional, = recommendations.validate({"recommendations": []}, unbound)
    assert provisional["task"] == "工程要求:fusion_requirement" and not release_gate.allowed(provisional)
    negated = dict(approved, engineering_documents=[dict(text="工程要求分别使用，不需要融合。")])
    assert discovery.engineering_fusion_targets(negated) == set()
    checked = [dict(candidate="C1", action="fusion", status="通过", reason="可核验")]
    gated = {("C1", "fusion"): dict(route="independent_grid_search")}
    verified_plan = recommendations.make_request(scan, approved, checked, gated, include_samples=False)
    recipes = verified_plan["tasks"][0]["allowed_recipes"]
    assert [recipe["steps"] for recipe in recipes] == [
        ["spatial.regrid.conservative", "fusion.series_missing_fallback", "spatial.blend"]]

def test_spatial_field_plugins_export(tmp_path, completed):
    """A final field plugin is still part of the evaluated spatial graph."""
    folder, _, display = completed
    original = (folder / 'product.nc').read_bytes()
    roots = {'quality.robust_spike_mask', 'units.harmonize', 'fusion.primary_weighted_mean'}
    graphs = json.loads((folder / 'graphs.json').read_text(encoding='utf8'))
    exported = set()
    for row in candidate_options(display):
        operation = graphs[row['key']]['operation']
        if operation not in roots:
            continue
        destination = tmp_path / (row['key'] + '.zip')
        export_evaluated_candidate(folder, row['key'], destination)
        with zipfile.ZipFile(destination) as archive:
            receipt = json.loads(archive.read('selection.json'))
            assert receipt['chosen_key'] == row['key']
            assert not receipt['deployment']['selection_performed']
            assert archive.read('selected-product.nc')
        exported.add(operation)
    assert exported == roots
    assert (folder / 'product.nc').read_bytes() == original


def test_missing_alternate_cannot_relabel_the_default_product_as_fusion():
    from ecodata.desktop.output_review import cards
    for alternate in (None, "product.nc"):
        outcome = dict(product="product.nc", candidate_product=alternate,
                       delivery_status="BASELINE_RETAINED", best={"source_family":"MULTISOURCE"},
                       selected_graph={"records":{"a":{"operation":"spatial.residual_idw"}}})
        record = dict(tool="platform_search", status="PASS", label="fusion", outcome=outcome)
        rows = cards({"research_records":[record]}, {"source_formats":["NetCDF"],"target_format":"NetCDF"})
        assert len(rows)==1 and rows[0]["title"]=="默认交付 · 单源背景"
        assert "product.nc" in rows[0]["reason"]
