"""Scope the original observation-gap dispatcher to the approved pair."""
from dataclasses import dataclass

import pandas as pd

from ecodata.models.task_dispatch import discover, dispatch_preparation, normalise

from .scan import AUTOMATIC_DEEP_READ_BYTES, read_selected


@dataclass(frozen=True)
class SelectedUpload:
    name: str
    payload: bytes

    def getvalue(self):
        return self.payload


def selected(scan, task):
    uploads, keys = [], set()
    rows = scan["rows"]
    if sum(rows[i]["bytes"] for i, _ in task["fields"]) > 64*1024**2:
        raise ValueError("观测缺失恢复核验超过 64 MiB，请提供字段子集")
    for index, variable in task["fields"]:
        row = rows[index]
        upload = SelectedUpload(row["name"], read_selected(row, limit=AUTOMATIC_DEEP_READ_BYTES))
        uploads.append(upload)
        keys.add((upload.name, variable))
    return uploads, keys


def verify(scan, task):
    uploads, keys = selected(scan, task)
    candidates, _ = discover(uploads)
    for table, fields in candidates:
        if (table["file"],table["field"]) not in keys:
            continue
        for field in fields:
            if (field["file"],field["field"]) in keys:
                normalise(table,field)
                return
    raise ValueError("原版观测缺失恢复需要带质量标记的实际缺失及匹配的 CF 背景场")


def run_dual_gap(uploads, keys, task_id, task, progress):
    import numpy as np
    from scipy.spatial import Delaunay, cKDTree
    from .gap_comparison import compare_series, donor_graph, series_result

    candidates, _ = discover(uploads)
    matches = [(table, field) for table, fields in candidates for field in fields
               if (table["file"],table["field"]) in keys and (field["file"],field["field"]) in keys]
    if len(matches) != 1:
        raise ValueError("观测补缺需要明确唯一的原观测与已核对背景场")
    table, source = matches[0]
    model, observations, _, gaps, _, contract = normalise(table, source)
    records = pd.concat([observations.rename(columns={"value":"measured"}),
                         gaps[["station_id","time","longitude","latitude"]]],ignore_index=True)
    if records.station_id.isna().any() or records.duplicated(["station_id","time"]).any():
        raise ValueError("观测补缺存在缺失或重复的站点与时刻")
    coords = np.column_stack([model.lon.values, model.lat.values])
    hull = Delaunay(coords)
    values = np.full(len(records), np.nan)
    # Restrict donor samples to an actual observation clock and the source hull.
    for timestamp, group in records.groupby("time"):
        xy = group[["longitude","latitude"]].to_numpy(float)
        field = model[table["quantity"]].sel(time=timestamp).values
        visible = np.isfinite(field)
        inside = hull.find_simplex(xy)>=0
        if visible.any() and inside.any():
            _, nearest = cKDTree(coords[visible]).query(xy[inside])
            values[group.index[inside]] = field[visible][nearest]
    records["background"] = values
    frame = records.set_index(["station_id","time"])
    result, report = compare_series(frame.measured,frame.background,variable=table["quantity"],unit=table["unit"],
                                    graph=donor_graph(task),station=True)
    for axis in ("longitude","latitude"):
        result[axis] = frame[axis].reindex(result.index)
    report["alignment"] = "declared_CF_exact_time_nearest_within_hull"
    report["input_contract"] = contract
    if progress:
        progress(f"已核对 CF 背景共同时间与空间覆盖；复跑主源与双源补缺。")
    return series_result([result],report,task_id=task_id,variable=table["quantity"],unit=table["unit"],
                         formats=["CSV","NetCDF"])


def run(scan, task_id, task, folder, model_id, progress):
    from ecodata.algorithms.platform_search import with_frozen_graphs
    from .local_search import model_request, pareto_comparison
    from .result_summary import ranked_candidates
    from .service import fusion_evidence

    uploads, keys = selected(scan,task)
    from .gap_comparison import MODEL_IDS
    if model_id in MODEL_IDS and task.get("dual_source_gap_recovery"):
        return run_dual_gap(uploads, keys, task_id, task, progress)
    folder.mkdir(parents=True)
    original = dispatch_preparation(uploads,model_id,folder,progress,
        task=dict(type="observation_gap_recovery",quantity=task["quantity"]),
        selected_fields=keys,initial_algorithms=list(dict.fromkeys(step for recipe in task["recipes"] for step in recipe)),
        request_builder=lambda request:with_frozen_graphs(model_request(request,model_id),task.get('recommended_graphs')))
    receipt, = original["manifest"]["preparation"]["tasks"]
    search = receipt["result"]
    product = folder/"task-1"/"recovered_observations.csv"
    frame = pd.read_csv(product)
    rankings = ranked_candidates(folder/"task-1"/"search",search)
    comparison = dict(best=search["best"],selected_graph=search["selected_graph"],
        recommendation_validation=search.get('recommendation_validation',[]),
        evidence=fusion_evidence(search),confirmed_initial=search["confirmed_initial"],
        rankings=rankings,pareto_comparison=pareto_comparison(rankings),
        portrait_strategy=search.get("portrait_strategy"),soft_guidance=search.get("soft_guidance"))
    return dict(files=[(product.name,product.read_bytes())],original_report=[dict(task=task_id,contract=receipt["report"])],
        grid_searches={task_id:comparison},search=None,source_formats=["CSV","NetCDF"],target_format="CSV",
        local=dict(artifacts=[dict(name=product.name,dimensions={"record":len(frame)},fields=list(frame.columns))],
            native_ready=False,reason="原观测和 QC 留在原列，估计值和状态另列，便于核对实际补到的位置。"))
