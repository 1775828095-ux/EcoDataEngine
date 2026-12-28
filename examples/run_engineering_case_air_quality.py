"""Bounded public-data case; orchestration of existing EcoData processing modules."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import time
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import export_structure, read_structure, raster_plane, table_dataset
from ecodata.recognition import recognise_file, inspect_dataset
from ecodata.optimization.downscaling import supported_regrid
from ecodata.fusion.standardized_residual import run_residual_task
from ecodata.interface.workflow import TrialRequest
from ecodata.models.adaptation import prepare_input, suggest_mapping
from ecodata.models.schema import validate_profile
from ecodata.evaluation.output_quality import validate_export

ROOT = Path(__file__).resolve().parent / "engineering_case_air_quality"
GEOS = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/"
AIRNOW = "https://files.airnowtech.org/airnow/2024/"
START = pd.Timestamp("2024-01-01")
K0 = int((START - pd.Timestamp("2018-01-01")) / pd.Timedelta(hours=1))
HOURS = tuple(range(0, 48, 6))
FIELDS = {"PM25": "ug/m3", "temperature": "degC", "wind": "m/s", "humidity": "%", "elevation": "m"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def fetch(url, path, manifest):
    """Cache immutable source responses, capped at 5 MB/file and 30 MB total."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        for attempt in range(2):
            try:
                with urlopen(url, timeout=45) as response:
                    content = response.read(5 * 1024 * 1024 + 1)
                break
            except HTTPError as exc:
                if attempt or exc.code not in {502, 503, 504}:
                    raise
        if len(content) > 5 * 1024 * 1024:
            raise ValueError(f"Source exceeds 5 MB limit: {url}")
        path.write_bytes(content)
    content = path.read_bytes()
    if sum(p.stat().st_size for p in (ROOT / "_sources").rglob("*") if p.is_file()) > 30 * 1024 * 1024:
        raise ValueError("Source archive exceeds 30 MB")
    manifest.append({"url": url, "path": str(path.relative_to(ROOT)), "bytes": len(content),
                     "sha256": hashlib.sha256(content).hexdigest()})
    return content


def parse_ascii(content, variable):
    """Read this server's numeric DAP ASCII subset, verifying shape and axes."""
    text = content.decode("ascii")
    match = re.search(rf"^{re.escape(variable)}, ((?:\[\d+\])+)$", text, re.M)
    if not match:
        raise ValueError(f"Missing DAP variable {variable}")
    shape = tuple(map(int, re.findall(r"\d+", match[1])))
    rows = []
    for line in text[match.end():].splitlines():
        if re.match(r"^\[", line):
            rows.extend(np.fromstring(line.split(",", 1)[1], sep=","))
        elif rows and re.match(r"^\w+, \[", line):
            break
    if len(rows) != np.prod(shape):
        raise ValueError("DAP subset numeric count does not match shape")
    axes = {}
    for name in ("time", "lat", "lon"):
        axis = re.search(rf"^{name}, \[(\d+)\]\s*\n([^\n]+)", text, re.M)
        if not axis:
            raise ValueError(f"Missing coordinate {name}")
        axes[name] = np.fromstring(axis[2], sep=",")
        if axes[name].size != int(axis[1]):
            raise ValueError(f"Invalid coordinate {name}")
    values = np.asarray(rows).reshape(shape)
    if values.ndim == 4:
        if values.shape[1] != 1:
            raise ValueError("Only declared surface singleton level supported")
        values = values[:, 0]
    if values.shape != tuple(len(axes[k]) for k in ("time", "lat", "lon")):
        raise ValueError("Unexpected subset dimensions")
    values[np.abs(values) > 1e14] = np.nan  # GEOS documented missing sentinel.
    return values, axes


def geos_subset(collection, variable, hours, lat_slice, lon_slice, manifest, level=False):
    base = GEOS + collection
    das = fetch(base + ".das", ROOT / "_sources" / (collection + ".das"), manifest).decode()
    if "00:30z01jan2018" not in das.lower() or "60mn" not in das.lower():
        raise ValueError("GEOS time origin/step changed; cannot infer timestamps")
    step = hours[1] - hours[0]
    subset = f"{variable}[{K0 + hours[0]}:{step}:{K0 + hours[-1]}]" + ("[0]" if level else "")
    subset += f"[{lat_slice}][{lon_slice}]"
    content = fetch(base + ".ascii?" + subset, ROOT / "_sources" / (variable + ".ascii"), manifest)
    values, axes = parse_ascii(content, variable)
    centers = START + pd.to_timedelta(np.asarray(hours), unit="h") + pd.Timedelta(minutes=30)
    if len(centers) != len(axes["time"]):
        raise ValueError("Unexpected source times")
    if not np.allclose(np.diff(axes["time"]), step / 24, atol=1e-8, rtol=0):
        raise ValueError("Source time spacing disagrees with requested hourly periods")
    return xr.DataArray(values, dims=("time", "lat", "lon"),
                        coords={"time": centers, "lat": axes["lat"], "lon": axes["lon"]},
                        attrs={"source_variable": variable, "source_url": base, "data_kind": "continuous",
                               "temporal_semantics": "mean", "cell_methods": "time: mean"})


def timed_grid(dataset, source):
    dataset.attrs.update(crs="EPSG:4326", spatial_x="lon", spatial_y="lat", source=source,
                         Conventions="CF-1.8", temporal_semantics="mean")
    dataset.lat.attrs.update(units="degrees_north", standard_name="latitude")
    dataset.lon.attrs.update(units="degrees_east", standard_name="longitude")
    dataset.time.attrs.update(standard_name="time", bounds="time_bnds")
    centers = dataset.time.values.astype("datetime64[ns]")
    dataset["time_bnds"] = (("time", "bnds"), np.column_stack((centers - np.timedelta64(30, "m"), centers + np.timedelta64(30, "m"))))
    for name in ("time", "time_bnds"):
        dataset[name].encoding.update(units="minutes since 2024-01-01 00:00:00", calendar="proleptic_gregorian")
    return dataset


def save_nc(dataset, path):
    content, filename, _ = export_structure(dataset, "NetCDF")
    quality = validate_export(dataset, content, filename, "NetCDF")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return quality


def download_inputs():
    manifest = []
    source = ROOT / "_sources"
    metadata = fetch(AIRNOW + "20240101/monitoring_site_locations.dat", source / "monitoring_site_locations.dat", manifest)
    sites = {}
    for line in metadata.decode("utf-8-sig", errors="replace").splitlines():
        p = line.split("|")
        if len(p) < 10 or p[1] != "PM2.5":
            continue
        lat, lon = float(p[8]), float(p[9])
        if 34 <= lat <= 34.5 and -118.25 <= lon <= -117.75:
            if p[0] in sites and sites[p[0]][1:] != (lat, lon):
                raise ValueError("Conflicting station coordinates")
            sites[p[0]] = (p[3], lat, lon)
    records = []
    for hour in HOURS:
        start = START + pd.Timedelta(hours=hour)
        day, stamp = start.strftime("%Y%m%d"), start.strftime("%Y%m%d%H")
        name = f"HourlyData_{stamp}.dat"
        raw = fetch(AIRNOW + day + "/" + name, source / name, manifest)
        for line in raw.decode("utf-8-sig", errors="replace").splitlines():
            p = line.split("|")
            if len(p) != 9 or p[2] not in sites or p[5] != "PM2.5":
                continue
            if p[6].upper() != "UG/M3":
                raise ValueError("Unexpected AirNow PM2.5 unit")
            actual = pd.to_datetime(p[0] + " " + p[1], format="%m/%d/%y %H:%M")
            if actual != start:
                raise ValueError("AirNow period disagrees with filename")
            name_station, lat, lon = sites[p[2]]
            records.append(dict(station_id=p[2], station_name=name_station, latitude=lat, longitude=lon,
                                time=(start + pd.Timedelta(minutes=30)).isoformat(), PM25=float(p[7]),
                                time_start=start.isoformat(), time_end=(start + pd.Timedelta(hours=1)).isoformat(),
                                unit="ug/m3", crs="EPSG:4326", qc_flag="VALID", source_quality="preliminary",
                                agency=p[8], source_file=name))
    frame = pd.DataFrame(records)
    if frame.empty or frame.time.nunique() != len(HOURS) or frame.duplicated(["station_id", "time"]).any():
        raise ValueError("Missing or ambiguous observations for selected periods")
    path = ROOT / "observation" / "pm25_station.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    bg = geos_subset("aqc_tavg_1hr_g1440x721_v1", "pm25_rh35_gcc", HOURS, "496:1:498", "247:1:249", manifest, True)
    bg.attrs.update(units="ug/m3", physical_variable="PM2.5", reference_humidity="35 percent")
    save_nc(timed_grid(bg.to_dataset(name="PM25"), "NASA GEOS-CF replay"), ROOT / "background" / "pm25_background.nc")
    fields = {}
    for var in ("t2m", "u10m", "v10m", "rh"):
        fields[var] = geos_subset("met_tavg_1hr_g1440x721_x1", var, tuple(range(48)), "494:2:500", "244:2:252", manifest, var == "rh")
    met = xr.Dataset(fields).rename(t2m="temperature", rh="humidity")
    met.temperature.attrs.update(units="K", long_name="2 metre air temperature")
    met.u10m.attrs.update(units="m/s")
    met.v10m.attrs.update(units="m/s")
    attrs = dict(met.humidity.attrs)
    met["humidity"] = met.humidity * 100
    met.humidity.attrs.update(attrs, units="%", vertical_location="GEOS model surface layer 72, not RH at 2 metres", source_unit="1", unit_conversion="fraction multiplied by 100")
    met["wind"] = np.hypot(met.u10m, met.v10m)
    met.wind.attrs.update(units="m/s", data_kind="continuous", cell_methods="time: mean", derivation="magnitude of hourly mean 10 m wind vector; not mean wind speed")
    met.attrs["actual_product"] = "NASA GEOS-CF; NOT ERA5 (requested example filename only)"
    save_nc(timed_grid(met, "NASA GEOS-CF replay; 0.5 degree subsample of native 0.25 degree grid"), ROOT / "meteorology" / "era5_sample.nc")
    service = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
    fetch(service + "?f=pjson", source / "usgs_service.json", manifest)
    params = dict(bbox="-118.375,33.875,-117.625,34.625", bboxSR=4326, imageSR=3857,
                  size="128,128", format="tiff", pixelType="F32", f="image",
                  renderingRule=json.dumps({"rasterFunction": "None"}))
    raw = fetch(service + "/exportImage?" + urlencode(params), source / "usgs_dem_raw.tif", manifest)
    dem = read_structure("dem.tif", raw).rename(value="elevation")
    dem.elevation.attrs.update(units="m", long_name="USGS 3DEP bare-earth elevation", data_kind="continuous")
    dem.attrs.update(source=service, export_variable="elevation", acquisition_note="Static current 3DEP mosaic; not asserted contemporaneous with January 2024")
    content, _, _ = export_structure(dem, "GeoTIFF")
    (ROOT / "terrain").mkdir(parents=True, exist_ok=True)
    (ROOT / "terrain" / "dem.tif").write_bytes(content)
    write_json(ROOT / "source_manifest.json", {"sources": manifest, "documentation": [
        "https://files.airnowtech.org/airnow/docs/HourlyDataFactSheet.pdf",
        "https://gmao.gsfc.nasa.gov/pubs/docs/Knowland1446.pdf"],
        "source_bytes": sum(p.stat().st_size for p in source.rglob("*") if p.is_file())})
    print(f"Downloaded bounded real subsets: {len(frame)} observations, {frame.station_id.nunique()} stations", flush=True)


def run_case():
    started = time.perf_counter()
    files = {"observation": ROOT / "observation/pm25_station.csv", "meteorology": ROOT / "meteorology/era5_sample.nc",
             "terrain": ROOT / "terrain/dem.tif", "background": ROOT / "background/pm25_background.nc"}
    data, descriptions = {}, {}
    for role, path in files.items():
        data[role], descriptor = recognise_file(path.name, path.read_bytes())
        descriptions[role] = descriptor.as_dict()
        if descriptor.time_coordinate:
            times = pd.to_datetime(data[role][descriptor.time_coordinate].values.ravel())
            descriptions[role]["time_range_utc"] = [str(times.min()), str(times.max())]
    # CSV has an explicit per-row unit field: confirm it, never guess from PM25.
    frame = pd.read_csv(files["observation"], dtype={"station_id": str})
    if set(frame.unit) != {"ug/m3"} or set(frame.crs) != {"EPSG:4326"}:
        raise ValueError("Observation source metadata require confirmation")
    data["observation"].PM25.attrs["units"] = "ug/m3"
    descriptions["observation"]["units"]["PM25"] = "ug/m3"
    descriptions["observation"]["unit_evidence"] = "Explicit CSV unit column, verified against AirNow UG/M3"
    bg, met, dem = data["background"], data["meteorology"], data["terrain"]
    met = met.sel(time=bg.time)
    if not np.array_equal(met.time_bnds.values, bg.time_bnds.values):
        raise ValueError("Different averaging periods; fusion refused")
    plan = ["CSV explicit units confirmed; hourly start timestamps shifted to interval centers with original bounds retained",
            "GEOS hourly meteorology: select the same 8 actual one-hour intervals (no interpolation across the 6-hour gaps)",
            "Meteorology 0.5-degree subsample -> background 0.25-degree grid: existing bilinear regrid",
            "USGS DEM EPSG:3857 -> EPSG:4326 and background grid: Rasterio/PROJ bilinear reprojection",
            "Temperature K -> degC via existing model unit conversion; relative humidity fraction -> percent documented at source import",
            "PM2.5 background + in-domain VALID AirNow stations: existing P2 nearest residual fusion, separately per time interval",
            "Retain raw residual fusion; explicitly bound negative PM2.5 to zero in model-input candidate, recording changes (not a validated improvement)",
            "Custom five-field scientific input matching; NetCDF export and independent read-back checks (not native CMAQ input)"]
    aligned = xr.Dataset()
    for variable in ("temperature", "humidity", "u10m", "v10m"):
        bundle = supported_regrid(EcoDataBundle(met), "bilinear", tuple(bg.lat.values), tuple(bg.lon.values), variable)
        aligned[variable] = bundle.dataset[variable]
    aligned["wind"] = np.hypot(aligned.u10m, aligned.v10m)
    aligned.wind.attrs.update(met.wind.attrs)
    values, transform, crs = raster_plane(dem, "elevation")
    target_transform = from_origin(float(bg.lon.min()) - .125, float(bg.lat.max()) + .125, .25, .25)
    terrain = np.full((bg.lat.size, bg.lon.size), np.nan, dtype=np.float64)
    reproject(values, terrain, src_transform=transform, src_crs=crs, src_nodata=np.nan,
              dst_transform=target_transform, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
    aligned["elevation"] = (("lat", "lon"), terrain[::-1])
    aligned.elevation.attrs.update(dem.elevation.attrs)
    fused, fusion_reports = [], []
    frame.time = pd.to_datetime(frame.time)
    for center in bg.time.values:
        rows = frame.loc[frame.time.eq(center)].copy()
        if rows.empty:
            raise ValueError(f"No real observations at {center}")
        rows["value"], rows["variable"] = rows.PM25, "PM2.5"
        result = run_residual_task([bg.sel(time=[center]).drop_vars("time_bnds"), table_dataset(rows, crs="EPSG:4326")],
                                   TrialRequest(variable="PM25", spatial_method="nearest", fusion_method="residual"))
        fused.append(result.output.drop_vars("time", errors="ignore").expand_dims(time=[center]))
        fusion_reports.append({"time": str(center), "stations": len(rows), "history": result.history})
    fused = timed_grid(xr.concat(fused, dim="time"), "GEOS-CF background + AirNow preliminary observations")
    quality_fused = save_nc(fused, ROOT / "output/fused_pm25.nc")
    raw_pm25 = fused.PM25
    negative = raw_pm25.values < 0
    bound_check = {"negative_cells_before": int(negative.sum()), "total_cells": int(raw_pm25.size),
                   "minimum_before": float(raw_pm25.min()), "maximum_absolute_change": float(max(0, -raw_pm25.min().item())),
                   "policy": "Explicit nonnegative physical-bound clipping for model-input candidate only; raw fused_pm25.nc retained",
                   "warning": "Clipping is not accuracy validation; nearest residual correction can produce spatial artifacts"}
    aligned["PM25"] = raw_pm25.clip(min=0)
    aligned.PM25.attrs.update(raw_pm25.attrs, physical_bound_policy=bound_check["policy"])
    aligned["PM25_bound_flag"] = (raw_pm25 < 0).astype(np.uint8)
    aligned.PM25_bound_flag.attrs.update(flag_values=np.array([0, 1], dtype=np.uint8),
                                       flag_meanings="unchanged clipped_to_nonnegative_bound", units="1")
    aligned = timed_grid(aligned, "See source_manifest.json; public real subsets, no synthetic physical fields")
    aligned.attrs.update(processing_plan=json.dumps(plan), native_model_adapter="not verified",
                         station_quality="AirNow preliminary; VALID denotes published valid observations, not regulatory validation")
    profile = {"schema_version": "1.0", "id": "engineering_air_quality_cf", "name": "工程空气质量标准化字段（自定义）", "version": "1.0",
               "category": "用户自定义", "reference_sources": ["examples/engineering_case_air_quality/README.md"],
               "status": "standardized_preprocessing", "output_format": "NetCDF", "temporal_resolution": "6h", "spatial_resolution_km": None,
               "inputs": [{"name": "air_quality_fields", "standard_name": "air_quality_fields", "unit": "model-specific",
                "data_type": "multidimensional_array", "formats": ["NetCDF"], "required": True, "temporal_resolution": "6h",
                "spatial_resolution_km": None, "depends_on": [], "aliases": [],
                "fields": [{"name": k, "standard_name": k, "unit": v, "data_type": "continuous", "required": True} for k, v in FIELDS.items()]}]}
    validate_profile(profile)
    descriptor = inspect_dataset("aligned.nc", aligned)
    mapping = suggest_mapping(profile["inputs"][0]["fields"], descriptor)
    output, match = prepare_input(aligned, descriptor, profile, mapping)
    if not match["ready"]:
        raise ValueError(f"Custom input matching failed: {match}")
    for name in FIELDS:
        if output[name].dtype.kind != "f" or not np.isfinite(output[name].values).all():
            raise ValueError(f"Output {name} has non-float or missing values")
    quality = save_nc(output, ROOT / "output/model_input.nc")
    report = {"success": True, "input_analysis": descriptions, "plan": plan, "model_matching": match,
              "fusion": fusion_reports, "physical_bounds": bound_check, "quality": quality, "fused_quality": quality_fused,
              "output_fields": {k: {"dtype": str(output[k].dtype), "unit": output[k].attrs["units"],
                                    "dims": output[k].dims, "min": float(output[k].min()), "max": float(output[k].max())} for k in FIELDS},
              "runtime_seconds": time.perf_counter() - started,
              "independent_accuracy": "No independent truth; MAE/RMSE not calculated",
              "limitations": ["Raw residual fusion generated negative PM2.5; model-input candidate explicitly clipped to zero, not validated reconstruction",
                              "GEOS-CF is not ERA5", "8 sampled hourly intervals across two days, not continuous 48-hour forcing",
                              "PM25 reference RH35 differs from unspecified station measurement conditioning; no humidity correction validated",
                              "DEM is current static mosaic, not historical January 2024 terrain", "No native model execution or adapter verification",
                              "Engineering runner orchestrates backend stages; homepage does not yet perform this heterogeneous four-source merge in one click"]}
    report["standardization_checks"] = {
        "background_meteorology_same_averaging_periods": bool(np.array_equal(met.time_bnds, bg.time_bnds)),
        "station_time_centers_match_background": bool(set(frame.time) == set(pd.to_datetime(bg.time.values))),
        "source_crs": {role: item["crs"] for role, item in descriptions.items()},
        "target_crs": output.attrs["crs"], "target_grid_step_degrees": [float(np.diff(bg.lon)[0]), float(np.diff(bg.lat)[0])],
        "source_and_target_extents": {role: item["extent"] for role, item in descriptions.items()},
        "target_center_extent": [float(bg.lon.min()), float(bg.lat.min()), float(bg.lon.max()), float(bg.lat.max())],
        "target_temperature_unit": "degC", "fusion_pm25_units_equal": bool(set(frame.unit) == {bg.PM25.attrs["units"]}),
        "note": "Geographic grid resolution is in degrees, not a fixed km grid; actual DEM service extent used"}
    write_json(ROOT / "output/input_analysis.json", descriptions)
    write_json(ROOT / "output/model_requirement.json", profile)
    write_json(ROOT / "output/engineering_report.json", report)
    print(json.dumps({"success": True, "output": str(ROOT / "output/model_input.nc"), "fields": report["output_fields"], "runtime_seconds": report["runtime_seconds"]}, ensure_ascii=False), flush=True)
    return output, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Fetch small public subsets, then execute")
    args = parser.parse_args()
    if args.download:
        download_inputs()
    run_case()
