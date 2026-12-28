# P3 synthetic PM2.5 dataset

Run `python examples/generate_p3_dataset.py` to reproduce every file with seed
`20260929`.

| File | Meaning |
|---|---|
| `p3_pm25_coarse_10km_48h.nc` | 6 x 6 hourly coarse input field |
| `p3_pm25_truth_2p5km_48h.nc` | 24 x 24 independent known reference truth |
| `p3_pm25_train_stations.csv` | 12 training stations used by constrained algorithms |
| `p3_pm25_validation_stations.csv` | 10 independent validation stations, never used during fitting |
| `split_manifest.json` | seed, grid-cell identities, zero-overlap assertion and SHA-256 hashes |

NetCDF field `value` is synthetic PM2.5 concentration in `ug m-3`, with
instantaneous temporal semantics and cell-mean spatial semantics. Coordinates
are rectilinear latitude/longitude centers in EPSG:4326. `grid_resolution_km`
records the intended nominal resolution.

Station CSV fields are `station_id`, `time`, `latitude`, `longitude`, exact
fine-grid indices, physical variable, value, unit, quality flag and split.
Training observations include reproducible small Gaussian measurement noise;
validation values equal the known truth at distinct grid cells. No station or
fine-grid cell appears in both splits.

This dataset is a controlled algorithm test and is not real environmental
evidence.
