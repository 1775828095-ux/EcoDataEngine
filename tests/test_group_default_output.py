"""Default download and desktop selection must refer to the same reviewed field."""
import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import (discovery, group_delivery, output_review, result_summary,
                              scan, selected_processing, service, windowed_grid_recipe as windows)


def example(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    clock = pd.date_range("2020-01-01", periods=48)
    wave = np.broadcast_to(np.repeat([-1., 1., -1., 1.], 2), (8, 8))
    offset = np.sin(np.arange(48))[:, None, None] * .2
    odd = np.arange(48)[:, None, None] % 2
    first = np.where(odd, 280., 300.) + offset + wave
    second = np.where(odd, first + 3, 300. + offset + 2*wave)
    rows = []
    for i, values in enumerate([first, second]):
        attrs = dict(temporal_semantics="instantaneous", units="K", spatial_semantics="grid_estimate",
                     physical_definition="2 m air temperature", physical_variable="air_temperature")
        ds = xr.Dataset({"air_temperature": (("time","lat","lon"), values, attrs)},
                        coords=dict(time=clock,lat=41.5-np.arange(8),lon=90.5+np.arange(8)),
                        attrs=dict(crs="EPSG:4326",source_id=f"input-{i}"))
        path = root / f"grid{i}.nc"
        ds.to_netcdf(path)
        rows.append(dict(ref=(path,None,None,None),name=path.name,bytes=path.stat().st_size,format="NetCDF"))
    task = dict(action="fusion",route="windowed_grid_recipe",quantity="air_temperature",unit="K",
                fields=[(i,"air_temperature") for i in (0,1)],field_metadata=[dict(name="air_temperature")]*2,
                search_after_rejection=dict(reason='trial'),recipes=[["raster_task.spatial.bilinear"]],
                mutation_reservation=dict(status="RESERVED",frozen_before_recommendation_review=True),
                mutation_confirmation_times=list(map(str,clock[-12:])))
    return dict(path=root,signature=tuple(scan.inventory(root)),rows=rows), task, first, second


def retained(task_id, task, template, times, fields, folder, model_id, progress):
    folder.mkdir(parents=True, exist_ok=True)
    baseline = dict(key="s0", rank=1, selected=True, phase="baseline", family="SINGLE_SOURCE",
                    algorithm="spatial.source", metrics=dict(RMSE=3.,MAE=2.,count=100))
    search = dict(delivery_status="BASELINE_RETAINED", rankings=[baseline],
                  evidence=dict(delivery_status="BASELINE_RETAINED"),best=baseline,
                  selected_graph=dict(key="s0",records={}))
    return template[task["quantity"]],search,"baseline"


def test_group_output_matches_cards_and_download_for_all_models(tmp_path,monkeypatch):
    data, task, first, second = example(tmp_path)
    # Fix only the incumbent. Fit, audit, deployment and archive readback use real data arrays.
    monkeypatch.setattr(windows,"mutate",retained)
    real = windows.grouped_window_product
    saved = []
    def replay(*args,**kwargs):
        if not saved:
            saved.append(real(*args,**kwargs))
        return saved[0]
    monkeypatch.setattr(windows,"grouped_window_product",replay)
    for model in discovery.MODELS:
        result = selected_processing.run(data,[("T",task)],tmp_path/model,model_id=model,mock=True)
        assert not result["failed_tasks"],result["failed_tasks"]
        search = result["grid_searches"]["T"]
        assert search["delivery_status"] == "GROUP_POLICY_ACCEPTED"
        assert not any(row["selected"] for row in search["rankings"])
        assert search["uniform_search"]["delivery_status"] == "BASELINE_RETAINED"
        assert not result["local"]["native_ready"]
        cards = output_review.cards(result, output_review.describe_output(result,None))
        winner, = [c for c in cards if c["selected"]]
        assert winner["proxy"] and winner["source_type"] == "融合"
        option, = [row for row in result_summary.candidate_options(result) if row["selected"]]
        assert option["metrics"] == winner["metrics"]
        assert option["source_type"] == winner["source_type"]
        with ZipFile(io.BytesIO(service.bundle(result))) as z:
            delivery = json.loads(z.read("desktop_validation.json"))["grid_searches"]["T"]["group_delivery"]
            assert delivery["default_file"] == "group-1-aligned-filled-fusion.nc"
            assert delivery["default_file"] in winner["reason"]
            raw = z.read(delivery["default_file"])
            with xr.open_dataset(io.BytesIO(raw)) as ds:
                field = ds.air_temperature.values
                assert not np.array_equal(field,first) and not np.array_equal(field,second)
                np.testing.assert_array_equal(field,saved[0][1].air_temperature.values)
                assert ds.attrs["evaluation_basis"] == "reduced_scale_grid_proxy"
            assert not any(n.endswith("grouped-proxy-fusion.nc") for n in z.namelist())
        with ZipFile(result_summary.export_station_candidate(option,tmp_path/f"{model}.zip")) as z:
            assert z.read("selected-product.nc") == raw


@pytest.mark.parametrize("model",discovery.MODELS)
def test_static_needs_real_reference_for_every_model(model):
    report = dict(status="FROZEN",reference_basis="independent_spatial_reference",
                  accuracy_confirmed=True,delivery_review=dict(recommended=True))
    def accepted(r, task=None):
        return group_delivery.can_deliver(task or {},r,dict(delivery_status="BASELINE_RETAINED"),model,static=True)
    assert accepted(report)
    assert not accepted(dict(report,reference_basis="reduced_scale_grid_proxy"))
    assert not accepted(dict(report,accuracy_confirmed=False))
    assert not accepted(report,dict(validation_station_tasks=[{}]))
