#!/usr/bin/env python3
"""Align the existing MAE persistence map with EDGAR, population density and elevation."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
MAE = HERE.parent / 'persistent_high_error_frequency_top10.nc'
GRID = ROOT / 'code/inflectionPoint/accuracyPoint/Europe/grid_mae_by_density.nc'
STATIC = ROOT / 'code/xgboostTrain/cache/static_features.nc'
EDGAR = ROOT / 'data/edgar_v8.1_nox_2022/v8.1_FT2022_AP_NOx_2022_TOTALS_emi.nc'
SPLITS = ROOT / 'code/xgboostTrain/outputs/splits/date_splits.csv'


def main():
    with xr.open_dataset(MAE) as source:
        response = source.load()
    with xr.open_dataset(GRID) as source:
        area = source.cell_area_km2.load()
    with xr.open_dataset(STATIC) as source:
        static = source[['Population_2023', 'Population_2024', 'elevation']].load()
    for source in [area, static]:
        for name in ['lat', 'lon']:
            np.testing.assert_array_equal(source[name].values, response[name].values)
    with xr.open_dataset(EDGAR) as source:
        attrs = dict(source.emissions.attrs)
        if attrs.get('substance') != 'NOx' or attrs.get('year') != '2022' or attrs.get('units') != 'Tonnes':
            raise ValueError(f'Unexpected EDGAR units or substance: {attrs}')
        emissions = source.emissions.sel(lat=response.lat, lon=response.lon,
                                         method='nearest', tolerance=1e-5).load()
    coordinate_difference = {name: float(np.max(np.abs(emissions[name].values-response[name].values)))
                             for name in ['lat', 'lon']}
    with SPLITS.open() as stream:
        dates = [r['date'] for r in csv.DictReader(stream) if r['split'] == 'test']
    years = Counter(int(d[:4]) for d in dates)
    assert len(dates) == 146 and set(years) == {2023, 2024}
    population = sum(static[f'Population_{year}'].values * count for year, count in years.items()) / len(dates)
    nox = emissions.values.astype(float)
    nox_density = nox * 1000 / area.values
    population_density = population / area.values
    elevation = static.elevation.values.astype(float)
    land = response.europe_land.values.astype(bool)
    valid = land & np.isfinite(nox_density) & np.isfinite(population_density) & np.isfinite(elevation)
    if np.any(nox_density[valid] < 0) or np.any(population_density[valid] < 0):
        raise ValueError('Negative emissions or population')
    denominator = int(response.attrs['frequency_denominator'])
    assert denominator == 132 and response.attrs['high_error_fraction_per_distance_group'] == .1
    y = response.high_error_count.values.astype(float)[valid] / denominator
    np.testing.assert_allclose(response.persistent_high_error_frequency_top10.values[valid], y, atol=1e-7)
    row, col = np.where(valid)
    lat, lon = response.lat.values[row], response.lon.values[col]
    frame = pd.DataFrame({'lat': lat, 'lon': lon, 'row': row, 'column': col,
                          'high_mae_count': response.high_error_count.values[valid],
                          'scenario_count': denominator, 'high_mae_frequency': y,
                          'area_km2': area.values[valid], 'nox_tonnes_cell_year': nox[valid],
                          'nox_kg_km2_year': nox_density[valid],
                          'population_test_day_weighted_persons_cell': population[valid],
                          'population_persons_km2': population_density[valid],
                          'elevation_m': elevation[valid]})
    X = np.column_stack((np.log10(1+frame.nox_kg_km2_year),
                         np.log10(1+frame.population_persons_km2), frame.elevation_m/1000, lon, lat))
    frame['log10_1p_nox_kg_km2_year'] = X[:, 0]
    frame['log10_1p_population_persons_km2'] = X[:, 1]
    for degrees in [2, 4, 8]:
        frame[f'block_{degrees}deg'] = (np.floor((lat-30)/degrees).astype(int)*1000
                                        + np.floor((lon+25)/degrees).astype(int))
    frame.to_csv(HERE/'gam_analysis_grid.csv', index=False)
    np.savez_compressed(HERE/'gam_analysis_grid.npz', X=X, y=y, raw=frame[
        ['nox_kg_km2_year','population_persons_km2','elevation_m']].values,
        lat=lat, lon=lon, row=row, column=col, area=area.values[valid],
        block2=frame.block_2deg.values, block4=frame.block_4deg.values, block8=frame.block_8deg.values)
    metadata = {'response': 'MAE persistence: top 10% within 20 distance strata, 44 densities x 3 repeats',
                'response_denominator': denominator, 'europe_land_cells': int(land.sum()),
                'complete_cells': int(valid.sum()), 'excluded_cells': int((land & ~valid).sum()),
                'edgar_inventory': 'EDGAR v8.1 NOx TOTALS 2022, not speciated NO2',
                'emissions_conversion': 'tonnes per cell per year * 1000 / CAMS cell area km2',
                'population_conversion': 'test-date-weighted 2023/2024 persons per cell / CAMS cell area km2',
                'test_dates_by_year': dict(years), 'elevation': 'Copernicus GLO-30 mean elevation in m, not terrain relief',
                'coordinate_max_difference_degrees': coordinate_difference,
                'zero_frequency_cells': int((y==0).sum()), 'one_frequency_cells': int((y==1).sum()),
                'blocks': {str(d): int(frame[f'block_{d}deg'].nunique()) for d in [2,4,8]},
                'predictor_transforms': ['log10(1 + NOx kg/km2/year)', 'log10(1 + persons/km2)',
                                         'elevation m / 1000', 'longitude degrees', 'latitude degrees'],
                'inputs': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [MAE, STATIC, EDGAR, SPLITS]},
                'sources': {'EDGAR': 'https://edgar.jrc.ec.europa.eu/dataset_ap81',
                            'pyGAM': 'https://pygam.readthedocs.io/en/latest/'}}
    (HERE/'data_provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k not in ['inputs','sources']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
