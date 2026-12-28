"""Run existing algorithms and persist independently reopened QA artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.interface.workflow import TrialRequest
from ecodata.io.structures import StructureRequest, export_structure, table_dataset, table_frame
from ecodata.recognition import recognise_file
from ecodata.task import ConversionTaskEngine
from ecodata.evaluation.self_check import PostConversionValidator, require_usable, validation_files
from ecodata.core.exceptions import ValidationError

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "output/information_loss_checks"
REAL_WATER = ROOT.parent / "水环境数据复用包_2026-09-30/02_整理数据/manual_2021_2025_multianalyte_source.csv"


def water_fixture():
    content = ("断面名称,采样时间,年份,月份,水质类别,氨氮(mg/L),化学需氧量(mg/L),qc_flag\n"
               "站A,2021-02-01,2021,2,III,0.11,5.2,VALID\n"
               "站B,2021-02-02,2021,2,II,0.20,6.1,VALID\n"
               "站C,2021-02-03,2021,2,III,,7.0,MISSING\n").encode("utf-8-sig")
    return recognise_file("synthetic_water_qa.csv", content)[0]


def resampling_fixture():
    values = np.full((20, 20), 10.)
    values[7, 7] = 86.
    ds = xr.Dataset({"value": (("y", "x"), values)}, coords={"x": np.arange(20)*1000.+500, "y": np.arange(20)*1000.+500},
                    attrs={"structure": "grid", "crs": "EPSG:3857", "spatial_x": "x", "spatial_y": "y", "grid_resolution_km": 1., "dataset_id": "synthetic-1km-qa"})
    ds.value.attrs.update(units="ug/m3", data_kind="continuous", physical_variable="PM2.5", spatial_semantics="cell_mean", valid_min=0.)
    return ds


def fusion_fixture():
    time = pd.Timestamp("2026-01-01")
    ds = xr.Dataset({"value": (("time", "lat", "lon"), np.full((1, 3, 3), 10.))},
                    coords={"time": [time], "lat": [30., 30.01, 30.02], "lon": [110., 110.01, 110.02]},
                    attrs={"structure": "grid", "crs": "EPSG:4326", "temporal_semantics": "instantaneous", "dataset_id": "synthetic-fusion-qa"})
    ds.value.attrs.update(units="ug/m3", data_kind="continuous", physical_variable="PM2.5", valid_min=0., temporal_semantics="instantaneous")
    frame = pd.DataFrame({"station_id": ["S1", "S2", "S3"], "time": [time]*3, "latitude": [30., 30., 30.02],
                          "longitude": [110., 110.02, 110.], "variable": ["PM2.5"]*3, "value": [12.]*3,
                          "unit": ["ug/m3"]*3, "qc_flag": ["VALID"]*3, "split": ["train"]*3})
    stations = table_dataset(frame)
    stations.attrs.update(crs="EPSG:4326", dataset_id="synthetic-training-stations-qa", temporal_semantics="instantaneous")
    return ds, stations


def save_case(name, result):
    folder = DESTINATION / name
    folder.mkdir(parents=True, exist_ok=True)
    content, filename, _ = result.export("NetCDF")
    (folder / filename).write_bytes(content)
    for filename, payload in result.validation_files().items():
        (folder / filename).write_bytes(payload)
    (folder / "processing_report.json").write_bytes(result.report_bytes())
    report = result.report["validation_report"]
    return {"case": name, "status": report["status"], "record_counts": [report[k]["record_count"] for k in ("before_profile", "after_profile")],
            "numerical_comparison": report["numerical_comparison"], "peak_loss": report["information_loss"]["peak_loss"],
            "conservation": report["information_loss"]["conservation_error"], "accuracy": report["accuracy"], "report": str(folder / "validation_report.json")}


def main():
    engine = ConversionTaskEngine()
    water = water_fixture()
    results = [save_case("csv_to_netcdf", engine.execute([water], StructureRequest(variable="氨氮"), TrialRequest(variable="氨氮")))]
    if REAL_WATER.exists():
        real, info = recognise_file(REAL_WATER.name, REAL_WATER.read_bytes())
        variable = next(name for name in info.variables if info.semantic_types[name] == "continuous")
        results.append(save_case("real_water_csv_to_netcdf", engine.execute([real], StructureRequest(variable=variable), TrialRequest(variable=variable))))
    grid = resampling_fixture()
    results.append(save_case("resample_1km_to_5km", engine.execute([grid], StructureRequest(variable="value", x="x", y="y"),
        TrialRequest(variable="value", target_spatial_resolution_km=5., spatial_method="conservative", spatial_semantics="cell_mean"))))
    background, stations = fusion_fixture()
    results.append(save_case("background_station_fusion", engine.execute([background, stations], StructureRequest(variable="value"),
        TrialRequest(variable="value", fusion_method="residual", spatial_method="nearest"), fuse=True)))
    for name, ds in (("synthetic_1km.nc", grid), ("synthetic_background.nc", background), ("synthetic_training_stations.nc", stations)):
        content, _, _ = export_structure(ds, "NetCDF")
        (DESTINATION / name).write_bytes(content)
    water_frame = table_frame(water).rename(columns={name: water[name].attrs.get("source_field_name", name) for name in water.data_vars})
    (DESTINATION / "synthetic_water_qa.csv").write_bytes(water_frame.to_csv(index=False).encode("utf-8-sig"))
    station_frame = table_frame(stations)
    station_frame["crs"] = stations.attrs["crs"]
    (DESTINATION / "synthetic_training_stations.csv").write_bytes(station_frame.to_csv(index=False).encode("utf-8-sig"))
    (DESTINATION / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    assert results[0]["status"] == "PASS"
    assert results[-2]["status"] == results[-1]["status"] == "WARN"
    assert results[-1]["accuracy"]["available"] is False
    broken = water.copy(deep=True)
    broken["氨氮"].attrs.pop("units")
    rejected = PostConversionValidator().validate(water, broken)
    try:
        require_usable(rejected)
    except ValidationError:
        folder = DESTINATION / "rejected_corrupt_conversion"
        folder.mkdir(parents=True, exist_ok=True)
        for filename, payload in validation_files(rejected).items():
            (folder / filename).write_bytes(payload)
    else:
        raise AssertionError("损坏结果应被拒绝")
    print(json.dumps([{key: case[key] for key in ("case", "status", "record_counts", "report")} for case in results], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
