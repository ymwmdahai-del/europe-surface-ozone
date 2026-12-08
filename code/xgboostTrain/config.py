#!/usr/bin/env python3
"""Central configuration for the European surface-O3 XGBoost pipeline."""
from __future__ import annotations

from datetime import date, timedelta
from os import environ
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parents[1]
DATA_DIR = Path(environ.get("OZONE_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()
PROCESSED_DIR = DATA_DIR / "processed_data"
CACHE_DIR = PROJECT_DIR / "cache"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"
LOG_DIR = OUTPUT_DIR / "logs"
SPLIT_DIR = OUTPUT_DIR / "splits"
SAMPLE_DIR = CACHE_DIR / "samples"

START_DATE = date(2023, 1, 1)
END_DATE = date(2024, 12, 31)
RANDOM_SEED = 20260714
GRID_ATOL = 1e-5
TARGET_TRAIN_SAMPLES = 5_000_000
TARGET_VALID_SAMPLES = 500_000
SCATTER_SAMPLES = 200_000

CAMS_COLUMNS = {
    "CAMS_tc_o3": (PROCESSED_DIR / "cams_o3_integral", "ozone_column_du", "cams_o3_tropospheric_column_europe_13utc_{date}.nc"),
    "CAMS_tc_co": (PROCESSED_DIR / "cams_co_integral", "co_column_du", "cams_co_tropospheric_column_europe_13utc_{date}.nc"),
    "CAMS_tcno2": (PROCESSED_DIR / "cams_no2_integral", "no2_column_du", "cams_no2_tropospheric_column_europe_13utc_{date}.nc"),
    "CAMS_tchcho": (PROCESSED_DIR / "cams_hcho_integral", "hcho_column_du", "cams_hcho_tropospheric_column_europe_13utc_{date}.nc"),
}

ERA5_FIELDS = {
    "d2m": ("era5_d2m", "2m_dewpoint_temperature"),
    "sp": ("era5_sp", "surface_pressure"),
    "ssrdc": ("era5_ssrdc", "surface_solar_radiation_downward_clear_sky"),
    "t2m": ("era5_t2m", "2m_temperature"),
    "u10": ("era5_u10", "10m_u_component_of_wind"),
    "v10": ("era5_v10", "10m_v_component_of_wind"),
}

STATIC_FEATURES = [
    "elevation", "LC_forest", "LC_shrub", "LC_grass", "LC_wetland",
    "LC_crop", "LC_urban", "LC_barren", "LC_water", "landCover",
]
BASE_DYNAMIC_FEATURES = list(CAMS_COLUMNS) + list(ERA5_FIELDS) + ["tropopause_height_agl"]
SLOW_FEATURES = ["MODIS_NDVI", "VIIRS_NTL", "Population"]
TIME_FEATURES = ["doy", "sin_doy", "cos_doy"]
LAG_FEATURES = [
    "t2m_lag1", "t2m_lag2", "ssrdc_lag1", "ssrdc_lag2",
    "NO2_cams_lag1", "HCHO_cams_lag1",
]
FEATURES = BASE_DYNAMIC_FEATURES + STATIC_FEATURES + SLOW_FEATURES + TIME_FEATURES + LAG_FEATURES
TARGET_NAME = "CAMS_o3_sfc"

LAG_SOURCES = {
    "t2m_lag1": ("t2m", 1), "t2m_lag2": ("t2m", 2),
    "ssrdc_lag1": ("ssrdc", 1), "ssrdc_lag2": ("ssrdc", 2),
    "NO2_cams_lag1": ("CAMS_tcno2", 1), "HCHO_cams_lag1": ("CAMS_tchcho", 1),
}

WORLD_COVER_GROUPS = {
    "LC_forest": (10,), "LC_shrub": (20,), "LC_grass": (30,),
    "LC_crop": (40,), "LC_urban": (50,), "LC_barren": (60, 70, 100),
    "LC_water": (80,), "LC_wetland": (90, 95),
}

XGBOOST_PARAMS = {
    "objective": "reg:squarederror", "eval_metric": "rmse",
    "n_estimators": 3000, "learning_rate": 0.03, "max_depth": 10,
    "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_lambda": 1.0, "tree_method": "hist", "random_state": RANDOM_SEED,
    "n_jobs": 56,
}


def all_dates(start: date = START_DATE, end: date = END_DATE):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def ensure_directories() -> None:
    for path in (CACHE_DIR, OUTPUT_DIR, MODEL_DIR, FIGURE_DIR, METRIC_DIR, LOG_DIR, SPLIT_DIR, SAMPLE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def date_token(day: date) -> str:
    return day.strftime("%Y_%m_%d")


def month_cache(year: int, month: int) -> Path:
    return CACHE_DIR / "dynamic" / f"dynamic_features_{year}_{month:02d}.nc"


def slow_cache(year: int) -> Path:
    return CACHE_DIR / "slow" / f"slow_features_{year}.nc"
