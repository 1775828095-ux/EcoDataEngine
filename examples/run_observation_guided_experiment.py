"""All baselines, fixed split and seed; raw/reference data are never modified."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import xarray as xr

from ecodata.fusion.neural_reconstruction import NeuralReconstructionConfig
from ecodata.fusion.neural_experiment import run_reconstruction_comparison, save_comparison
from ecodata.fusion.neural_inputs import read_experiment_grid, read_experiment_stations

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--background', type=Path)
    parser.add_argument('--stations', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--auxiliary', type=Path, action='append', default=[])
    parser.add_argument('--background-time', help='Explicit actual time for a single GeoTIFF')
    parser.add_argument('--background-unit', help='Explicit unit if absent from metadata')
    parser.add_argument('--station-value-column', default='value')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20261009)
    parser.add_argument('--validation-stations', type=int, default=20)
    args = parser.parse_args()
    data = ROOT/'examples'/'datasets'
    if (args.background is None) != (args.stations is None):
        parser.error('--background and --stations must be supplied together')
    if args.background:
        background = read_experiment_grid(args.background.name, args.background.read_bytes(),
                         timestamp=args.background_time, unit=args.background_unit)
        if 'time' not in background.dims:
            parser.error('Background has no time; confirm --background-time')
        stations = read_experiment_stations(args.stations.name, args.stations.read_bytes(), value_column=args.station_value_column)
        inputs = [args.background, args.stations, *args.auxiliary]
        reference = read_experiment_grid(args.reference.name, args.reference.read_bytes()) if args.reference else None
        if args.reference:
            inputs.append(args.reference)
    else:
        paths = [data/'p3_pm25_coarse_10km_48h.nc', data/'p3_pm25_train_stations.csv',
                 data/'p3_pm25_validation_stations.csv', data/'p3_pm25_truth_2p5km_48h.nc']
        background, reference = xr.load_dataset(paths[0]), xr.load_dataset(paths[3])
        stations = pd.concat([pd.read_csv(paths[1]), pd.read_csv(paths[2])], ignore_index=True)
        inputs = paths
    auxiliary = [read_experiment_grid(path.name, path.read_bytes()) for path in args.auxiliary]
    result = run_reconstruction_comparison(background, stations, evaluation_truth=reference, auxiliaries=auxiliary,
        config=NeuralReconstructionConfig(epochs=args.epochs, seed=args.seed, validation_station_count=args.validation_stations))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT/'output'/'observation_guided_experiments'/stamp
    save_comparison(result, output, input_paths=inputs)
    print(result['comparison'].to_string(index=False))
    print(f'OUTPUT: {output}')

if __name__ == '__main__':
    main()
