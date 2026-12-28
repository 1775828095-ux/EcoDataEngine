"""Reproduce integration cases using public adapters, not duplicate algorithms."""
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.engines.grid import GridEngine
from ecodata.engines.units import UnitEngine
from ecodata.engines.validation import ValidationEngine
from ecodata.interface.workflow import TrialRequest
from ecodata.io.structures import StructureRequest, table_frame
from ecodata.models.adapters.ioapi_reader import CmaqIOAPIReader
from ecodata.recognition import recognise_file
from ecodata.task import ConversionTaskEngine
from open_source_integration.datasets import kriging_fixture

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def main():
    inputs, outputs = ROOT/"examples/open_source_integration", ROOT/"output/open_source_integration"
    inputs.mkdir(parents=True, exist_ok=True); outputs.mkdir(parents=True, exist_ok=True)
    summary = {"synthetic_comparison": True, "seed": 710, "training_stations": 60, "independent_validation_stations": 25,
               "validation_used_for_training_or_tuning": False,
               "versions": {name: version(name) for name in ["cf-xarray","pint-xarray","gstools","compliance-checker","xskillscore","xesmf","numpy","pandas","scipy"]}}
    csv = "station_id,氨氮(mg/L),年份,地区\nA,0.11,2021,甲\nB,0.23,2021,乙\n".encode("utf-8-sig")
    (inputs/"water_units.csv").write_bytes(csv)
    water, descriptor = recognise_file("water_units.csv", csv)
    save_json(outputs/"csv_to_netcdf/input_analysis.json", descriptor.as_dict())
    water["氨氮"] = UnitEngine().convert(water["氨氮"], "ug/L")
    result = ConversionTaskEngine().execute([water], StructureRequest(variable="氨氮"), TrialRequest(variable="氨氮"))
    content, _, _ = result.export("NetCDF")
    (outputs/"csv_to_netcdf/water.nc").write_bytes(content)
    for name, content in result.validation_files().items():
        (outputs/"csv_to_netcdf"/name).write_bytes(content)
    summary["csv_to_netcdf"] = {"integrity_status": result.report["validation_report"]["status"],
        "cf_status": result.report["validation_report"]["standards_compliance"]["status"],
        "reason": "保留中文源字段可无损，但 CF 命名要求未满足；没有自动冒充 CF PASS"}
    source = xr.Dataset({"value": (("lat","lon"), [[1.,2.],[3.,4.]], {"units":"1"})},
        coords={"lat":[1.,2.],"lon":[1.,2.]}, attrs={"crs":"EPSG:4326"})
    target_grid = xr.Dataset(coords={"lat":[1.25,1.75],"lon":[1.25,1.75]}, attrs={"crs":"EPSG:4326"})
    source.to_netcdf(inputs/"source_grid.nc", engine="h5netcdf")
    target_grid.to_netcdf(inputs/"target_grid.nc", engine="h5netcdf")
    source, _ = recognise_file("source_grid.nc", (inputs/"source_grid.nc").read_bytes())
    target_grid, _ = recognise_file("target_grid.nc", (inputs/"target_grid.nc").read_bytes())
    status = GridEngine.availability()
    regridded, record = GridEngine().regrid(source, target_grid, "bilinear")
    regridded.to_netcdf(outputs/"regridded.nc", engine="h5netcdf")
    summary["grid"] = {"xesmf": status, "actual_run": record, "values": regridded.value.values.tolist()}
    background, stations, dem, truth = kriging_fixture()
    background.to_netcdf(inputs/"background_grid.nc", engine="h5netcdf")
    dem.to_netcdf(inputs/"dem_grid.nc", engine="h5netcdf")
    frame = table_frame(stations)
    frame["crs"] = "EPSG:3857"
    frame = frame.rename(columns={"PM25":"PM25(ug/m3)"})
    for split, name in [("train","stations_train.csv"),("validation","stations_validation.csv")]:
        frame[frame.split == split].to_csv(inputs/name, index=False, encoding="utf-8-sig")
    # The fitting pipeline receives train data ONLY. Holdout is evaluated afterwards.
    training, _ = recognise_file("stations_train.csv", (inputs/"stations_train.csv").read_bytes())
    held = table_frame(stations).query("split == 'validation'")
    comparisons = []
    for method in ("ordinary_kriging","universal_kriging","external_drift_kriging"):
        started = perf_counter()
        result = ConversionTaskEngine().execute([background,training,dem], StructureRequest(variable="PM25"),
            TrialRequest(variable="PM25", fusion_method=method, covariates=("elevation",) if method.startswith("external") else ()), fuse=True)
        prediction = result.output.PM25.interp(x=xr.DataArray(held.x.values,dims="station"), y=xr.DataArray(held.y.values,dims="station"))
        metrics = ValidationEngine.skill(prediction, xr.DataArray(held.PM25.values,dims="station"), independent=True)
        full = ValidationEngine.skill(result.output.PM25,truth,independent=True)
        result.report["独立验证"] = metrics
        result.report["精度指标可用"] = metrics["available"]
        result.report["精度说明"] = "独立验证站在拟合完成后才采样评估，未用于拟合或调参"
        result.report["validation_report"]["accuracy"] = metrics
        content, _, _ = result.export("NetCDF")
        folder = outputs/method; folder.mkdir(parents=True,exist_ok=True)
        (folder/"estimated_PM25.nc").write_bytes(content)
        for name, content in result.validation_files().items():
            (folder/name).write_bytes(content)
        save_json(folder/"processing_report.json",result.report)
        comparisons.append({"method":method,"validation_RMSE":metrics["RMSE"],"validation_MAE":metrics["MAE"],
                            "validation_bias":metrics["bias"],"correlation":metrics["correlation"],
                            "full_field_RMSE":full["RMSE"],"runtime_seconds":perf_counter()-started})
    pd.DataFrame(comparisons).to_csv(outputs/"kriging_comparison.csv",index=False,encoding="utf-8-sig")
    summary["kriging_comparison"] = comparisons
    good = xr.Dataset({"temperature": ("row",[280.,281.],{"units":"K","standard_name":"air_temperature"})},
        attrs={"Conventions":"CF-1.8","title":"Explicit synthetic compliance test","history":"Test with declared semantics"})
    summary["cf_declared_example"] = ValidationEngine.compliance(bytes(good.to_netcdf()))
    summary["acdd_diagnostic"] = ValidationEngine.compliance(bytes(good.to_netcdf()),acdd=True)
    profile = inputs/"cmaq_official/ic_profile_CB05.dat"
    summary["cmaq_official_profile"] = CmaqIOAPIReader().inspect(profile,format="icon_profile")
    summary["cmaq_native_netcdf_test"] = {"status":"NOT_COMPLETED","reason":"小型官方 ICON ASCII 已读；未取得对应新版官方 I/O API NetCDF/MCIP 小样例，不下载 GB 级基准数据"}
    save_json(outputs/"integration_results.json",summary)
    print(json.dumps({"output":str(outputs),"comparison":comparisons,"cf_status":summary["cf_declared_example"]["status"],"xesmf_available":status["available"]},ensure_ascii=False))


if __name__ == "__main__":
    main()
