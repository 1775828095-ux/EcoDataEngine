"""Reproducible, small inputs for the format/structure conversion page."""
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.interface.workflow import run_structure_trial
from ecodata.io.structures import StructureRequest, dumps, read_structure


def main():
    root = Path(__file__).resolve().parents[1]
    demo_root = root / "老师演示数据"
    target = demo_root / "01_格式互转"
    target.mkdir(parents=True, exist_ok=True)
    lat = np.array([30.25, 30.75, 31.25, 31.75])
    lon = np.array([110.25, 110.75, 111.25, 111.75])
    value = np.arange(16, dtype=float).reshape(4, 4) + 20
    ds = xr.Dataset({"value": (("lat", "lon"), value)}, coords={"lat": lat, "lon": lon}, attrs={"crs": "EPSG:4326", "source": "synthetic_format_demo"})
    ds.value.attrs.update(units="ug m-3", physical_variable="PM2.5", temporal_semantics="instantaneous")
    frame = ds.to_dataframe().reset_index().rename(columns={"lat": "latitude", "lon": "longitude"})
    frame["station_id"] = [f"{i:03d}" for i in range(1, len(frame)+1)]
    frame["qc_flag"] = "VALID"
    frame["label"] = "模拟数据"
    frame.to_csv(target / "01_混合字段表格.csv", index=False, encoding="utf-8-sig")
    ds.to_netcdf(target / "02_规则网格.nc", engine="h5netcdf")
    with h5py.File(target / "03_原生HDF5.h5", "w") as handle:
        field = handle.create_dataset("science/PM25", data=value)
        field.attrs["units"] = "ug m-3"
        handle.create_dataset("longitude", data=lon)
        handle.create_dataset("latitude", data=lat)
        handle.attrs["purpose"] = "synthetic format conversion test"
    raster = run_structure_trial(ds, StructureRequest(), "GeoTIFF")
    (target / "04_地理栅格.tif").write_bytes(raster.export("GeoTIFF")[0])
    features = []
    for index, (left, right) in enumerate(((110, 111), (111, 112)), start=1):
        geometry = {"type": "Polygon", "coordinates": [[[left, 30], [right, 30], [right, 32], [left, 32], [left, 30]]]}
        features.append({"type": "Feature", "properties": {"class_id": index, "region": f"分区{index}"}, "geometry": geometry})
    content = dumps({"type": "FeatureCollection", "features": features}).encode()
    (target / "05_分区矢量.geojson").write_bytes(content)
    vector = read_structure("regions.geojson", content)
    shape = run_structure_trial(vector, StructureRequest(variable="class_id"), "Shapefile ZIP")
    (target / "06_分区Shapefile.zip").write_bytes(shape.export("Shapefile ZIP")[0])
    qp_target = demo_root / "02_QP算法"
    qp_target.mkdir(parents=True, exist_ok=True)
    for name in (
        "p3_pm25_coarse_10km_48h.nc", "p3_pm25_train_stations.csv",
        "p3_pm25_validation_stations.csv", "p3_pm25_truth_2p5km_48h.nc",
    ):
        shutil.copy2(root / "examples" / "datasets" / name, qp_target / name)
    print(f"Generated format and QP demo files: {demo_root}")


if __name__ == "__main__":
    main()
