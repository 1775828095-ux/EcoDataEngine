#!/usr/bin/env python3
"""Generate a conservative SWAT+ native-text candidate from Daymet A data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ecodata.io.structures import read_structure
from ecodata.models.adapters.swat_plus import SWATPlusAdapter


A_WEATHER = Path(r"C:\Users\ASUS\Documents\Codex\2026-10-02\wo\outputs\SWAT_验证\02_原始数据_A\daymet_2020_2021.nc")
TEMPLATE = Path(r"C:\Users\ASUS\Documents\Codex\2026-10-02\wo\outputs\SWAT_验证\03_官方标准输入_B2\model_inputs")
OUTPUT = Path(r"C:\Users\ASUS\Documents\Codex\2026-10-02\wo\outputs\SWAT_验证\04_平台输出_B\native_text_template_mode_v2")


def main() -> None:
    dataset = read_structure(A_WEATHER.name, A_WEATHER.read_bytes())
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(dataset.time.values),
            "precipitation": dataset.precipitation.values,
            "air_temperature_max": dataset.air_temperature_max.values,
            "air_temperature_min": dataset.air_temperature_min.values,
        }
    )
    config = {
        "project_name": "monocacy_swat_plus_candidate",
        "start": "2020-01-01",
        "end": "2021-12-31",
        "station": {
            "name": "wgn_sta1",
            "latitude": float(dataset.attrs.get("latitude", 39.6791)),
            "longitude": float(dataset.attrs.get("longitude", -77.2345)),
            "elevation": 115.0,
        },
        "weather": frame.to_dict(orient="records"),
        "template_mode": "topology_and_defaults",
    }
    adapter = SWATPlusAdapter()
    files = adapter.package(config, template_dir=TEMPLATE)
    adapter.save_package(OUTPUT, config, template_dir=TEMPLATE)
    validation = json.loads(files["validation_report.json"])
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
