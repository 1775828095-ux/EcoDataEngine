from __future__ import annotations

from pathlib import Path

import xarray as xr

from ecodata.interface.workflow import TrialRequest, run_grid_trial


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "datasets" / "p3_pm25_coarse_10km_48h.nc"
OUTPUT = ROOT / "output" / "trial_platform"


def main() -> None:
    source = xr.load_dataset(SOURCE, engine="h5netcdf")
    result = run_grid_trial(
        source,
        TrialRequest(
            target_spatial_resolution_km=2.5,
            spatial_method="auto",
            variable="value",
            temporal_semantics="instantaneous",
            unit="ug m-3",
        ),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "ecodata_result.nc").write_bytes(result.netcdf_bytes())
    (OUTPUT / "ecodata_result.csv").write_bytes(result.csv_bytes())
    (OUTPUT / "ecodata_report.json").write_bytes(result.report_bytes())
    print(f"OK shape={result.output['value'].shape} runtime={result.runtime_seconds:.6f}s")


if __name__ == "__main__":
    main()
