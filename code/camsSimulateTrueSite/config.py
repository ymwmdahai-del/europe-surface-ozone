#!/usr/bin/env python3
"""Configuration and immutable baseline contract for the real-site experiment."""
from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CODE_DIR = PROJECT_DIR.parent
XGB_DIR = CODE_DIR / "xgboostTrain"
SITE_SIM_DIR = CODE_DIR / "siteDensitySimulation"
EUROPE_DIR = CODE_DIR / "inflectionPoint" / "accuracyPoint" / "Europe"
for path in (XGB_DIR, SITE_SIM_DIR, EUROPE_DIR):
    if str(path) not in sys.path:
        sys.path.append(str(path))

_spec = spec_from_file_location("_real_site_baseline_config", XGB_DIR / "config.py")
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load xgboostTrain/config.py")
_baseline = module_from_spec(_spec)
_spec.loader.exec_module(_baseline)

FEATURES = list(_baseline.FEATURES)
STATIC_FEATURES = list(_baseline.STATIC_FEATURES)
BASE_DYNAMIC_FEATURES = list(_baseline.BASE_DYNAMIC_FEATURES)
LAG_FEATURES = list(_baseline.LAG_FEATURES)
LAG_SOURCES = dict(_baseline.LAG_SOURCES)
TARGET_NAME = _baseline.TARGET_NAME
XGBOOST_PARAMS = dict(_baseline.XGBOOST_PARAMS)
RANDOM_SEED = _baseline.RANDOM_SEED
GRID_ATOL = _baseline.GRID_ATOL
START_DATE, END_DATE = _baseline.START_DATE, _baseline.END_DATE
CACHE_DIR = XGB_DIR / "cache"  # read-only baseline cache

def month_cache(year: int, month: int) -> Path:
    return CACHE_DIR / "dynamic" / f"dynamic_features_{year}_{month:02d}.nc"

def slow_cache(year: int) -> Path:
    return CACHE_DIR / "slow" / f"slow_features_{year}.nc"

MONITOR_PATH = CODE_DIR.parent / "data" / "monitorSite" / "EU_monitor_hourly_O3_combined.nc"
ACTUAL_SITE_CSV = EUROPE_DIR / "actual_monitor_sites_2023_2024.csv"
ACTUAL_NETWORK_SUMMARY = EUROPE_DIR / "actual_network_assessment_summary.json"
BASELINE_SPLITS = XGB_DIR / "outputs" / "splits" / "date_splits.csv"
BASELINE_METADATA = XGB_DIR / "outputs" / "models" / "model_metadata.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"
LOCAL_CACHE_DIR = PROJECT_DIR / "cache"
SITE_DIR = LOCAL_CACHE_DIR / "sites"
SAMPLE_DIR = LOCAL_CACHE_DIR / "samples"
MODEL_DIR = OUTPUT_DIR / "models"
METRIC_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"
STATE_DIR = OUTPUT_DIR / "state"
GRID_SHAPE = (420, 700)
LAT_RANGE = (30.05, 71.95)
LON_RANGE = (-24.95, 44.95)
THRESHOLDS = (5.0, 10.0)
SCATTER_SAMPLES = 200_000
PILOT_DAYS_PER_SPLIT = 2
PILOT_ESTIMATORS = 20
FULL_ESTIMATORS = 3000


def ensure_directories() -> None:
    for path in (LOCAL_CACHE_DIR, SITE_DIR, SAMPLE_DIR, MODEL_DIR, METRIC_DIR,
                 FIGURE_DIR, LOG_DIR, STATE_DIR):
        path.mkdir(parents=True, exist_ok=True)
