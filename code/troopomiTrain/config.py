#!/usr/bin/env python3
"""Configuration for the real-station TROPOMI-to-surface-O3 experiment."""
from __future__ import annotations
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[1]
DATA_DIR = ROOT / "data"
TROPOMI_DIR = DATA_DIR / "tropomi"
BASELINE_DIR = PROJECT_DIR.parent / "xgboostTrain"
BASELINE_CACHE = BASELINE_DIR / "cache"
BASELINE_SPLITS = BASELINE_DIR / "outputs/splits/date_splits.csv"
MONITOR_FILE = DATA_DIR / "monitorSite/EU_monitor_hourly_O3_combined.nc"
SITE_FILE = PROJECT_DIR.parent / "inflectionPoint/accuracyPoint/Europe/actual_monitor_sites_2023_2024.csv"

CACHE_DIR = PROJECT_DIR / "cache"
COLLOCATION_DIR = CACHE_DIR / "tropomi_station_daily"
SAMPLE_DIR = CACHE_DIR / "samples"
IMPUTATION_CACHE_DIR = CACHE_DIR / "random_imputation"
IMPUTATION_SAMPLE_DIR = IMPUTATION_CACHE_DIR / "samples"
GRID_COLLOCATION_DIR = CACHE_DIR / "tropomi_grid_daily"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
METRIC_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"
STATE_DIR = OUTPUT_DIR / "state"

START_DATE, END_DATE = date(2023, 1, 3), date(2024, 12, 31)
RANDOM_SEED = 20260714
OBSERVATION_HOUR_UTC = 13
OBS_MIN, OBS_MAX = 0.0, 500.0
COLLOCATION_RADIUS_KM = 20.0
DU_MOL_M2 = 4.4615e-4
PILOT_DAYS = 2
PILOT_ESTIMATORS = 20
FULL_ESTIMATORS = 3000
SCATTER_SAMPLES = 200_000
DISTANCE_EDGES_KM = (0, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2500)
RANDOM_SPLIT_FRACTIONS = (0.70, 0.10, 0.20)  # train, valid, test record fractions
GRID_PREDICTION_DIR = OUTPUT_DIR / "grid_predictions"

TROPOMI_PRODUCTS = {
    "TROPOMI_tc_o3": {"folder": "europe_o3_profiles", "variable": "ozone_tropospheric_column", "qa": 0.5},
    "TROPOMI_tc_co": {"folder": "co", "variable": "carbonmonoxide_total_column", "qa": 0.5},
    "TROPOMI_tcno2": {"folder": "no2", "variable": "nitrogendioxide_tropospheric_column", "qa": 0.75},
    "TROPOMI_tchcho": {"folder": "hcho", "variable": "formaldehyde_tropospheric_vertical_column", "qa": 0.5},
}

STATIC_FEATURES = ["elevation", "LC_forest", "LC_shrub", "LC_grass", "LC_wetland", "LC_crop", "LC_urban", "LC_barren", "LC_water", "landCover"]
METEO_FEATURES = ["d2m", "sp", "ssrdc", "t2m", "u10", "v10", "tropopause_height_agl"]
SLOW_FEATURES = ["MODIS_NDVI", "VIIRS_NTL", "Population"]
TIME_FEATURES = ["doy", "sin_doy", "cos_doy"]
LAG_FEATURES = ["t2m_lag1", "t2m_lag2", "ssrdc_lag1", "ssrdc_lag2", "NO2_tropomi_lag1", "HCHO_tropomi_lag1"]
FEATURES = list(TROPOMI_PRODUCTS) + METEO_FEATURES + STATIC_FEATURES + SLOW_FEATURES + TIME_FEATURES + LAG_FEATURES
assert len(FEATURES) == 33

XGBOOST_PARAMS = {"objective": "reg:squarederror", "eval_metric": "rmse", "n_estimators": FULL_ESTIMATORS, "learning_rate": 0.03, "max_depth": 10, "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "tree_method": "hist", "random_state": RANDOM_SEED, "n_jobs": 56}

def baseline_month(year: int, month: int) -> Path: return BASELINE_CACHE / "dynamic" / f"dynamic_features_{year}_{month:02d}.nc"
def baseline_slow(year: int) -> Path: return BASELINE_CACHE / "slow" / f"slow_features_{year}.nc"
def ensure_directories() -> None:
    for path in (CACHE_DIR, COLLOCATION_DIR, SAMPLE_DIR, IMPUTATION_CACHE_DIR, IMPUTATION_SAMPLE_DIR, GRID_COLLOCATION_DIR, OUTPUT_DIR, MODEL_DIR, METRIC_DIR, FIGURE_DIR, LOG_DIR, STATE_DIR, GRID_PREDICTION_DIR): path.mkdir(parents=True, exist_ok=True)
