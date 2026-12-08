#!/usr/bin/env python3
"""Reproduce the MAE top-10% persistence method using the original sample MAPE."""
from datetime import datetime, timezone
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr
import xgboost as xgb
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CODE = Path(__file__).resolve().parents[3] / 'code'
MAE_DIR = CODE / 'paper/解释平均站点间距下的MAE差异来源'
CACHE = HERE / 'mape_persistent_top10_cache'
STEM = HERE / 'persistent_high_mape_frequency_top10'
sys.path.insert(0, str(CODE / 'siteDensitySimulation/code'))
import plot_spacing_comparison as original


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mae_method = load_module('mae_persistence', MAE_DIR / 'plot_persistent_high_mae_top10.py')
map_style = load_module('mae_map_style', CODE / 'paper/redraw_spatial_maps_with_borders.py')


def add_country_boundaries(axis, features):
    """Match the dark outlines and thin white edging in the existing MAE PNG."""
    import matplotlib.patheffects as effects
    for feature in features:
        for ring in map_style.exterior_rings(feature['geometry']):
            coordinates = np.asarray(ring)
            breaks = np.flatnonzero(np.abs(np.diff(coordinates[:, 0])) > 5) + 1
            for segment in np.split(coordinates, breaks):
                if len(segment) > 1:
                    axis.plot(segment[:, 0], segment[:, 1], color='#373d45', linewidth=.65,
                              zorder=3, clip_on=True,
                              path_effects=[effects.Stroke(linewidth=1.1, foreground='white'),
                                            effects.Normal()])


map_style.add_country_boundaries = add_country_boundaries


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare_samples(days, land, source_contract):
    """Read the unchanged FeatureStore once; reuse the same samples for all models."""
    CACHE.mkdir(exist_ok=True)
    contract = {'test_dates': [d.isoformat() for d in days], 'grid_mae_contract': source_contract,
                'sample_rule': 'FeatureStore.valid AND europe_land; zero targets excluded only for MAPE'}
    marker = CACHE / 'samples_complete.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['contract'] != contract:
            raise ValueError('Sample cache does not match the original experiment')
        print('Reusing complete sample cache', flush=True)
        return (np.load(CACHE / 'X.npy', mmap_mode='r'),
                np.load(CACHE / 'y.npy', mmap_mode='r'),
                np.load(CACHE / 'positions.npy', mmap_mode='r'))
    maximum_rows = int(land.sum()) * len(days)
    with original.FeatureStore() as store:
        if not (np.array_equal(store.lat, LAT) and np.array_equal(store.lon, LON)):
            raise ValueError('FeatureStore coordinates differ from the original map')
        first_x, _, _ = store.matrix(days[0])
        features = first_x.shape[1]
        del first_x
        x_cache = np.lib.format.open_memmap(CACHE / 'X_work.npy', mode='w+', dtype='float32',
                                           shape=(maximum_rows, features))
        y_cache = np.lib.format.open_memmap(CACHE / 'y_work.npy', mode='w+', dtype='float32',
                                           shape=(maximum_rows,))
        positions = np.lib.format.open_memmap(CACHE / 'positions_work.npy', mode='w+', dtype='int32',
                                             shape=(maximum_rows,))
        offset = 0
        for number, day in enumerate(days, 1):
            matrix, target, valid = store.matrix(day)
            keep = valid & land.ravel()
            cells = np.flatnonzero(keep)
            end = offset + len(cells)
            x_cache[offset:end] = matrix[keep]
            y_cache[offset:end] = target[keep]
            positions[offset:end] = cells
            offset = end
            if number % 10 == 0 or number == len(days):
                print(f'Test samples: {number}/{len(days)} dates; {offset:,} records', flush=True)
        # Store arrays with their actual lengths, so padding never enters predictions.
        np.save(CACHE / 'X.npy', x_cache[:offset])
        np.save(CACHE / 'y.npy', y_cache[:offset])
        np.save(CACHE / 'positions.npy', positions[:offset])
        del x_cache, y_cache, positions
    for name in ['X_work.npy', 'y_work.npy', 'positions_work.npy']:
        (CACHE / name).unlink()
    save_json(marker, {'contract': contract, 'sample_count': offset, 'features': features})
    return (np.load(CACHE / 'X.npy', mmap_mode='r'), np.load(CACHE / 'y.npy', mmap_mode='r'),
            np.load(CACHE / 'positions.npy', mmap_mode='r'))


def main():
    global LAT, LON
    started = time.monotonic()
    with xr.open_dataset(original.GRID_MAE_PATH) as source:
        ds = source.load()
    LAT, LON = ds.lat.values, ds.lon.values
    land = ds.europe_land.values.astype(bool)
    days = original.read_test_days()
    if len(days) != 146 or ds.sizes['density'] != 44 or ds.sizes['repeat'] != 3:
        raise ValueError('Expected the original 44 densities x 3 repeats and 146 test dates')
    models = [original.MODEL_DIR / original.scenario_name(d, r) / 'model.json'
              for d in range(1, 45) for r in range(3)]
    if not all(p.is_file() for p in models):
        raise FileNotFoundError('An original trained model is missing')
    X, y, positions = prepare_samples(days, land, ds.attrs['contract_sha256'])
    y = np.asarray(y, dtype=np.float64)
    nonzero = y != 0
    positions = np.asarray(positions)
    counts = np.bincount(positions, minlength=land.size)
    percentage_counts = np.bincount(positions[nonzero], minlength=land.size)
    if not np.array_equal(counts.reshape(land.shape), ds.valid_test_days.isel(density=0).values):
        raise ValueError('Valid test-date counts differ from the original MAE experiment')
    print(f'Building prediction matrix: {X.shape}; nonzero targets: {int(nonzero.sum()):,}', flush=True)
    matrix = xgb.DMatrix(X, nthread=12)
    del X
    cells = np.flatnonzero(land.ravel())
    lat_grid, lon_grid = np.meshgrid(LAT, LON, indexing='ij')
    grid_xyz = mae_method.xyz(lat_grid[land], lon_grid[land])
    sites = mae_method.read_nested_sites()
    flags = np.zeros(land.size, dtype=np.uint16)
    mae_flags = np.zeros(land.size, dtype=np.uint16)
    coverage = np.zeros(land.size, dtype=np.uint16)
    records, validations = [], []
    source_files = []
    for d in range(1, 45):
        cache_path = CACHE / f'grid_mape_d{d:02d}.npz'
        model_paths = [original.MODEL_DIR / original.scenario_name(d, r) / 'model.json' for r in range(3)]
        model_metadata = [{'path': str(p), 'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                          for p in model_paths]
        source_files.extend(model_metadata)
        if cache_path.exists():
            with np.load(cache_path) as saved:
                if json.loads(str(saved['models'].item())) != model_metadata:
                    raise ValueError(f'Model files changed at density {d}')
                mape_fields = saved['grid_mape'].copy()
                validations.extend(json.loads(str(saved['validation'].item())))
        else:
            mape_fields, density_validation = [], []
            ensemble_sum = np.zeros(len(y), dtype=np.float32) if d in original.SELECTED_DENSITY_INDICES else None
            for r, path in enumerate(model_paths):
                t = time.monotonic()
                booster = xgb.Booster()
                booster.load_model(path)
                booster.set_param({'device': 'cuda:1', 'nthread': 12})
                best = booster.attr('best_iteration')
                iteration_range = (0, int(best) + 1) if best is not None else (0, 0)
                prediction = booster.predict(matrix, validate_features=False, iteration_range=iteration_range)
                if ensemble_sum is not None:
                    ensemble_sum += prediction
                absolute_error = np.abs(prediction.astype(np.float64) - y)
                mae = np.divide(np.bincount(positions, weights=absolute_error, minlength=land.size),
                                counts, out=np.full(land.size, np.nan), where=counts > 0)
                mae_difference = float(np.nanmax(np.abs(mae.reshape(land.shape) - ds.grid_mae.values[d-1, r])))
                if mae_difference > 0.001:
                    raise ValueError(f'MAE reproduction failed for density {d}, repeat {r+1}: {mae_difference}')
                mape = np.divide(np.bincount(positions[nonzero],
                                            weights=100 * absolute_error[nonzero] / np.abs(y[nonzero]),
                                            minlength=land.size), percentage_counts,
                                 out=np.full(land.size, np.nan), where=percentage_counts > 0)
                mape_fields.append(mape.reshape(land.shape).astype(np.float32))
                density_validation.append({'density': d, 'repeat': r+1,
                                           'max_abs_mae_reproduction_difference': mae_difference})
                print(f'MAPE {d:02d}/44 repeat {r+1}/3: {time.monotonic()-t:.1f}s; '
                      f'MAE check max difference {mae_difference:.7f}', flush=True)
                del booster, prediction, absolute_error
            if ensemble_sum is not None:
                ensemble_error = np.abs(ensemble_sum.astype(np.float32) / np.float32(3) - y)
                ensemble_mape = np.divide(np.bincount(positions[nonzero],
                                          weights=100 * ensemble_error[nonzero] / np.abs(y[nonzero]),
                                          minlength=land.size), percentage_counts,
                                          out=np.full(land.size, np.nan), where=percentage_counts > 0)
                reference = original.CACHE_DIR / f'density_{d:02d}.npz'
                with np.load(reference) as saved:
                    metadata = json.loads(str(saved['metadata'].item()))
                    if metadata != original.cache_metadata(original.read_density_rows()[d-1], days, model_paths):
                        raise ValueError(f'Original MAPE figure cache changed at density {d}')
                    delta = float(np.nanmax(np.abs(ensemble_mape.reshape(land.shape) - saved['mape_mean'])))
                if delta > 0.02:
                    raise ValueError(f'Original ensemble MAPE reproduction failed at density {d}: {delta}')
                density_validation.append({'density': d, 'original_figure_ensemble_mape_max_difference_pp': delta})
                print(f'Original MAPE figure check at density {d}: max difference {delta:.7f} percentage points', flush=True)
                del ensemble_sum, ensemble_error, ensemble_mape
            mape_fields = np.stack(mape_fields)
            np.savez_compressed(cache_path, grid_mape=mape_fields, models=json.dumps(model_metadata),
                                validation=json.dumps(density_validation))
            validations.extend(density_validation)
        for r in range(3):
            n_sites = int(ds.site_count.values[d-1])
            tree = cKDTree(mae_method.xyz(sites[r+1][:n_sites, 0], sites[r+1][:n_sites, 1]))
            chord, _ = tree.query(grid_xyz, k=1, workers=12)
            distance = mae_method.EARTH_RADIUS_KM * 2 * np.arcsin(np.clip(chord / 2, 0, 1))
            mape = mape_fields[r].ravel()[cells]
            if not np.isfinite(mape).all():
                raise ValueError(f'Incomplete MAPE coverage at density {d}, repeat {r+1}')
            groups = mae_method.quantile_groups(distance, mae_method.N_DISTANCE_GROUPS)
            high = np.zeros(len(cells), dtype=bool)
            mae_high = np.zeros(len(cells), dtype=bool)
            old_mae = ds.grid_mae.values[d-1, r].ravel()[cells]
            for group in range(mae_method.N_DISTANCE_GROUPS):
                members = groups == group
                cutoff = np.quantile(mape[members], 0.9)
                high[members] = mape[members] >= cutoff
                mae_high[members] = old_mae[members] >= np.quantile(old_mae[members], 0.9)
            flags[cells[high]] += 1
            mae_flags[cells[mae_high]] += 1
            coverage[cells] += 1
            records.append({'density': d, 'repeat': r+1, 'valid_cells': len(cells),
                            'high_mape_cells': int(high.sum()), 'high_mape_fraction': float(high.mean())})
        print(f'Density {d:02d}/44 complete; total elapsed {(time.monotonic()-started)/60:.1f} min', flush=True)
    with xr.open_dataset(MAE_DIR / 'persistent_high_error_frequency_top10.nc') as old:
        if not np.array_equal(mae_flags.reshape(land.shape), old.high_error_count.values):
            raise ValueError('Distance grouping does not reproduce the existing MAE frequency map')
    if not (coverage[cells] == 132).all():
        raise ValueError('Frequency denominator must equal 132 for every European land cell')
    frequency = np.full(land.size, np.nan, dtype=np.float32)
    frequency[cells] = flags[cells] / 132
    frequency = frequency.reshape(land.shape)
    result = xr.Dataset({
        'persistent_high_mape_frequency_top10': (('lat', 'lon'), frequency),
        'high_error_count': (('lat', 'lon'), flags.reshape(land.shape)),
        'scenario_coverage': (('lat', 'lon'), coverage.reshape(land.shape)),
        'nonzero_target_test_days': (('lat', 'lon'), percentage_counts.reshape(land.shape).astype(np.uint16)),
        'europe_land': (('lat', 'lon'), land.astype(np.uint8))}, coords={'lat': LAT, 'lon': LON},
        attrs={'definition': 'Highest-MAPE 10% within 20 equal-count nearest-training-station-distance groups per density x repeat.',
               'frequency_denominator': 132, 'density_levels': 44, 'repeats': 3, 'test_days': 146,
               'distance_quantile_groups': 20, 'high_error_fraction_per_distance_group': 0.1,
               'mape_definition': 'Temporal mean of 100*abs(prediction-target)/abs(target); excludes target==0.',
               'aggregation': 'Each original model evaluated independently; repeats are not ensembled for persistence.',
               'mae_method_reproduced_exactly': 1, 'source_figure': str(original.MAPE_OUTPUT_DIR / (original.MAPE_FIGURE_STEM+'.png')),
               'grid_mae_contract_sha256': ds.attrs['contract_sha256'],
               'created_utc': datetime.now(timezone.utc).isoformat()})
    result.persistent_high_mape_frequency_top10.attrs['units'] = '1'
    result.to_netcdf(STEM.with_suffix('.nc'))
    map_style.BOUNDARIES = json.loads(map_style.BOUNDARY_PATH.read_text())['features']
    map_style.save_map(LAT, LON, land, frequency * 100,
                       'Persistent high-MAPE frequency (top 10% within each distance group)',
                       'High-MAPE frequency (%)', 'magma_r', STEM, limits=(0, 100))
    with STEM.with_name(STEM.name+'_scenario_checks.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {**result.attrs, 'valid_land_cells': len(cells), 'test_sample_count': len(y),
               'zero_target_samples_excluded_from_mape': int((~nonzero).sum()),
               'frequency_percent_quantiles': {str(q): float(np.quantile(frequency[land]*100, q))
                                               for q in [0, .25, .5, .75, .9, .95, 1]},
               'mean_frequency_percent': float(frequency[land].mean()*100),
               'cells_frequency_at_least_50_percent': int((frequency[land] >= .5).sum()),
               'numerical_validation': validations, 'source_models': source_files,
               'elapsed_minutes': (time.monotonic()-started)/60,
               'outputs': [str(STEM.with_suffix(ext)) for ext in ['.png', '.pdf', '.nc']]}
    save_json(STEM.with_name(STEM.name+'_summary.json'), summary)
    print('COMPLETED', json.dumps({k:summary[k] for k in ['valid_land_cells','mean_frequency_percent','elapsed_minutes','outputs']}), flush=True)


if __name__ == '__main__':
    main()
