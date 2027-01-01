"""Check the filenames and evidence shown for a windowed grid comparison."""
import io
import re

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import output_review, selected_processing, windowed_grid_recipe
from ecodata.desktop.gap_comparison import rename_default_file


def _review(verdict):
    return dict(verdict=verdict, reference_basis="reduced_scale_grid_proxy",
                uniform_routing=dict(launch_groups=verdict != "UNIFORM_VALIDATED"),
                three_way_confirmation=dict(global_best={"RMSE": 2.3}, fixed_stratum={"RMSE": 2.2},
                                            dynamic_regime={"RMSE": 1.9}))


def test_export_records_final_artifact_names_per_task(tmp_path, monkeypatch):
    def product(value):
        ds = xr.Dataset(dict(temp=(("y", "x"), np.full((2, 2), value), {"units": "K"})))
        return bytes(ds.to_netcdf(engine="h5netcdf"))

    def capture(scan, tid, task, *args, **kwargs):
        default = "aligned-filled-fusion.nc"
        comparison = "grouped-proxy-fusion.nc"
        review = dict(_review("UNIFORM_VALIDATED"), group_delivery_status="COMPARISON_ONLY")
        return dict(files=[(default, product(280.)), (comparison, product(281.))],
                    source_formats=["NetCDF"], target_format="NetCDF",
                    original_report=[dict(task=tid, default_product=default,
                                          group_product=comparison, group_review=review)],
                    local=dict(artifacts=[dict(name=default), dict(name=comparison)], reason="ok"))

    monkeypatch.setattr(selected_processing, "assert_current", lambda *a, **kw: None)
    monkeypatch.setattr(windowed_grid_recipe, "run", capture)
    task = dict(route="windowed_grid_recipe", fields=[], recipes=[], quantity="temp")
    result = selected_processing._run({}, [("C1:fusion", dict(task, target_format="HDF5-NetCDF")),
                                           ("C2:fusion", task)], tmp_path)
    assert not result["failed_tasks"]
    files = dict(result["files"])
    summaries = output_review.selection_summaries([], [], [], result=result)
    proxy = {row["task"]: row for row in summaries if row.get("proxy")}
    assert set(proxy) == {"C1:fusion", "C2:fusion"}
    for i, extension in enumerate(("h5", "nc"), 1):
        entry = result["original_report"][i-1]["report"][0]
        row = proxy[entry["task"]]
        for kind, name, value in (("default_product", "aligned-filled-fusion", 280.),
                                  ("group_product", "grouped-proxy-fusion", 281.)):
            filename = f"group-{i}-{name}.{extension}"
            assert entry[kind] == filename and filename in row["reason"]
            if i == 1:
                assert result["dynamic_regime_report"][kind] == filename
            with xr.open_dataset(io.BytesIO(files[filename]), engine="h5netcdf") as ds:
                np.testing.assert_array_equal(ds.temp.values, value)
        assert "未验证独立实测精度" in row["reason"] and "未替换默认文件" in row["reason"]


@pytest.mark.parametrize("verdict", ["UNIFORM_VALIDATED", "DYNAMIC_VALIDATED", "FIXED_VALIDATED",
                                     "PRUNED_TO_GLOBAL", "GROUP_AUDIT_FAILED"])
def test_grid_summary_distinguishes_proxy_from_default_in_both_languages(verdict):
    pytest.importorskip("PySide6")
    from ecodata.desktop.i18n import english

    accepted = verdict.endswith("_VALIDATED")
    original = dict(_review(verdict), default_product="default.nc",
                    group_product="comparison.nc" if accepted else None)
    review, = rename_default_file([original], lambda name: "group-1-" + name)
    assert original["default_product"] == "default.nc"
    assert review["group_product"] == ("group-1-comparison.nc" if accepted else None)
    row, = output_review.selection_summaries([], [], [], result=dict(dynamic_regime_report=review))
    title, reason = english(row["title"]), english(row["reason"])
    assert "Proxy evaluation" in title and "independent observations" in reason
    assert verdict in reason and "group-1-default.nc" in reason
    assert not re.search(r"[\u3400-\u9fff]", title + reason)
    if accepted:
        assert "group-1-comparison.nc" in reason and "did not replace" in reason
    else:
        assert "No grid comparison file" in reason and "passed" not in reason
