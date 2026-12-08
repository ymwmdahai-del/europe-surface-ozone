"""Recompute CAMS test errors and join archived out-of-sample station predictions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import label
from scipy.spatial import cKDTree
import xarray as xr
from xgboost import XGBRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cams-code-dir', type=Path, required=True,
                        help='CAMS real-layout simulation code directory')
    parser.add_argument('--station-tables', type=Path, required=True,
                        help='Directory containing station assignments and holdout predictions')
    parser.add_argument('--frequency-file', type=Path, required=True,
                        help='NetCDF of persistent high MAE frequency across the 132 scenarios')
    parser.add_argument('--output', type=Path, required=True, help='Output grid-day CSV path')
    args = parser.parse_args()

    sys.path.insert(0, str(args.cams_code_dir.resolve()))
    from common import feature_hash, load_feature_store, read_splits
    from config import FEATURES, METRIC_DIR, MODEL_DIR, SITE_DIR

    tables = args.station_tables
    with xr.open_dataset(METRIC_DIR / 'test_period_spatial_fields_full.nc') as field:
        lat, lon = field.lat.values, field.lon.values
        cams_period = field.temporal_mae.values
        land = (field.assessment_land.values == 1) & (field.valid_test_days.values > 0)
        assert int(field.test_days) == 146 and land.sum() == 68486
    with xr.open_dataset(args.frequency_file) as field:
        assert np.array_equal(field.lat, lat) and np.array_equal(field.lon, lon)
        frequency = field.persistent_high_error_frequency_top10.values.astype(float)

    valid = land & np.isfinite(frequency) & np.isfinite(cams_period)
    both_high = (valid & (frequency >= np.quantile(frequency[valid], .90)) &
                 (cams_period >= np.quantile(cams_period[valid].astype(float), .90)))
    components, _ = label(both_high, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(components.ravel())
    first, second = np.argsort(sizes[1:])[-2:][::-1] + 1
    assert (sizes[first], sizes[second]) == (486, 402)
    xx, yy = Transformer.from_crs(4326, 3035, always_xy=True).transform(*np.meshgrid(lon, lat))
    locations = np.column_stack([xx.ravel(), yy.ravel()]) / 1000
    distance = [cKDTree(locations[components.ravel() == i]).query(locations)[0] for i in (first, second)]

    stations = pd.read_csv(tables / 'spatial_fold_assignment.csv')
    mapping = pd.read_csv(SITE_DIR / 'station_to_cams_grid.csv').set_index('station_id')
    row = np.abs(lat[:, None] - stations.latitude.to_numpy()).argmin(axis=0)
    col = np.abs(lon[:, None] - stations.longitude.to_numpy()).argmin(axis=0)
    stations['cell'] = row * len(lon) + col
    archived = stations.station_id.map(mapping.grid_index)
    assert (stations.loc[archived.notna(), 'cell'] == archived.dropna()).all()
    assert stations.station_index.is_unique

    test_days = set(read_splits()['test'])
    predictions = {}
    station_counts = {}
    for key, file in [('random', 'random_record_test'), ('whole', 'random_whole_station'),
                      ('spatial', 'spatial_cv')]:
        table = pd.read_csv(tables / (file + '_predictions.csv.gz'), parse_dates=['date'])
        assert len(table) == (171022 if key == 'random' else 847209)
        table.date = table.date.dt.date
        assert not table.duplicated(['station_index', 'date']).any()
        table['cell'] = table.station_index.map(stations.set_index('station_index').cell)
        assert table.cell.notna().all()
        table['error'] = (table.predicted_o3 - table.observed_o3).abs()
        table = table[table.date.isin(test_days) & land.ravel()[table.cell]]
        grouped = table.groupby(['date', 'cell']).error
        predictions[key] = grouped.mean()
        station_counts[key] = grouped.size()
    assert predictions['whole'].index.equals(predictions['spatial'].index)
    assert station_counts['whole'].equals(station_counts['spatial'])

    paired = pd.concat(predictions, axis=1).sort_index().reset_index()
    model = XGBRegressor()
    metadata = json.loads((MODEL_DIR / 'model_metadata_full.json').read_text())
    assert metadata['feature_order_sha256'] == feature_hash(FEATURES)
    assert metadata['feature_order'] == FEATURES
    model.load_model(MODEL_DIR / 'real_site_xgboost_full.json')
    model.set_params(n_jobs=4, device='cpu')

    chunks = []
    with load_feature_store()() as store:
        assert np.array_equal(lat, store.lat) and np.array_equal(lon, store.lon)
        for index, (day, daily) in enumerate(paired.groupby('date'), 1):
            matrix, reference, available = store.matrix(day)
            assert matrix.shape == (len(lat) * len(lon), len(FEATURES))
            daily = daily.loc[available[daily.cell]].copy()
            cells = daily.cell.to_numpy()
            if len(cells):
                daily['cams'] = np.abs(model.predict(matrix[cells]) - reference[cells])
                chunks.append(daily)
            if index == 1 or index % 20 == 0:
                print(f'Processed {index}/{paired.date.nunique()} test dates', file=sys.stderr, flush=True)

    result = pd.concat(chunks, ignore_index=True)
    cells = result.cell.to_numpy()
    result['lon'] = lon[cells % len(lon)]
    result['lat'] = lat[cells // len(lon)]
    result[['x_km', 'y_km']] = locations[cells]
    result['cams_period'] = cams_period.ravel()[cells]
    result['frequency'] = frequency.ravel()[cells]
    result['alps_km'], result['balkans_km'] = [values[cells] for values in distance]
    result['random_records'] = station_counts['random'].reindex(pd.MultiIndex.from_frame(result[['date', 'cell']])).fillna(0).to_numpy()
    assert result.cams.notna().all()
    assert result.random.notna().sum() == 30777 and result.random_records.sum() == 31350
    assert result.loc[result.random.notna(), 'cell'].nunique() == 1758
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
