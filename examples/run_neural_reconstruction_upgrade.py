"""Fixed-seed 48-hour baseline/UNO comparison; reference truth evaluates only."""
import json
from pathlib import Path
import pandas as pd
import xarray as xr
from ecodata.fusion.neural_reconstruction import NeuralReconstructionConfig, run_neural_reconstruction

ROOT = Path(__file__).resolve().parents[1]

def main():
    data = ROOT / 'examples' / 'datasets'
    output = ROOT / 'output' / 'neural_reconstruction_upgrade'
    output.mkdir(parents=True, exist_ok=True)
    background = xr.load_dataset(data / 'p3_pm25_coarse_10km_48h.nc')
    reference = xr.load_dataset(data / 'p3_pm25_truth_2p5km_48h.nc')
    stations = pd.concat([pd.read_csv(data / 'p3_pm25_train_stations.csv'),
                          pd.read_csv(data / 'p3_pm25_validation_stations.csv')])
    rows = []
    for backend in ('fno', 'multiscale_uno'):
        result = run_neural_reconstruction(background, stations, evaluation_truth=reference,
            config=NeuralReconstructionConfig(epochs=40, backend=backend))
        result.field.to_netcdf(output / f'{backend}.nc', engine='h5netcdf')
        result.station_predictions.to_csv(output / f'{backend}_stations.csv', index=False)
        (output / f'{backend}_report.json').write_text(json.dumps(result.report, ensure_ascii=False, indent=2), encoding='utf-8')
        rows.append({'backend': backend, **result.report['metrics'], 'seconds': result.report['runtime_seconds']})
        print(json.dumps(rows[-1]), flush=True)
    pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)

if __name__ == '__main__':
    main()
