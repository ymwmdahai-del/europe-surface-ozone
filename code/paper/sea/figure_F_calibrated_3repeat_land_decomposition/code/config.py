#!/usr/bin/env python3
"""Isolated configuration for random continental-land station Bias experiments."""
from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CODE_DIR = PROJECT_DIR.parents[3]
TRUE_STATION_DIR = CODE_DIR / "sea" / "trueStation"
XGB_DIR = CODE_DIR / "xgboostTrain"
for path in (XGB_DIR, TRUE_STATION_DIR):
    if str(path) not in sys.path:
        sys.path.append(str(path))

_spec = spec_from_file_location("_land_random_baseline_config", XGB_DIR / "config.py")
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load xgboostTrain/config.py")
_base = module_from_spec(_spec); _spec.loader.exec_module(_base)
FEATURES = list(_base.FEATURES)
STATIC_FEATURES = list(_base.STATIC_FEATURES)
BASE_DYNAMIC_FEATURES = list(_base.BASE_DYNAMIC_FEATURES)
LAG_FEATURES = list(_base.LAG_FEATURES)
LAG_SOURCES = dict(_base.LAG_SOURCES)
TARGET_NAME = _base.TARGET_NAME
XGBOOST_PARAMS = dict(_base.XGBOOST_PARAMS)
RANDOM_SEED = _base.RANDOM_SEED

BASELINE_CACHE = XGB_DIR / "cache"
def month_cache(year: int, month: int) -> Path:
    return BASELINE_CACHE / "dynamic" / f"dynamic_features_{year}_{month:02d}.nc"
def slow_cache(year: int) -> Path:
    return BASELINE_CACHE / "slow" / f"slow_features_{year}.nc"

BASELINE_SPLITS = XGB_DIR / "outputs" / "splits" / "date_splits.csv"
DOMAIN_FILE = TRUE_STATION_DIR / "cache" / "domains" / "module2_domains.nc"
ORIGINAL_CURVES = TRUE_STATION_DIR / "outputs" / "metrics" / "bias_decomposition_curves_full.csv"
ORIGINAL_FIGURE_DIR = TRUE_STATION_DIR / "outputs" / "figures"

EXPERIMENT_TAG = "distance_calibrated_v2"
CACHE_DIR = PROJECT_DIR / "cache" / EXPERIMENT_TAG
NETWORK_DIR = CACHE_DIR / "networks"
SAMPLE_DIR = CACHE_DIR / "samples"
MATERIALIZED_DIR = CACHE_DIR / "materialized"
OUTPUT_DIR = PROJECT_DIR / "outputs" / EXPERIMENT_TAG
MODEL_DIR = OUTPUT_DIR / "models"
METRIC_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"
STATE_DIR = OUTPUT_DIR / "state"

GRID_SHAPE = (420, 700)
N_LEVELS = 11
N_REPEATS = 3
CALIBRATION_MAX_FRACTION = .40
CALIBRATION_CANDIDATES = 36
MIN_CALIBRATION_CELLS = 8
FULL_ESTIMATORS = 3000
PILOT_ESTIMATORS = 20
PILOT_LEVELS = (0, 5, 10)
PILOT_REPEATS = (0, 1, 2)
PILOT_DAYS = 2
BOOTSTRAP_REPLICATES = 1000
EARTH_RADIUS_KM = 6371.0088
DISTANCE_EDGES_KM = (0, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2500)


def ensure_directories() -> None:
    for path in (CACHE_DIR, NETWORK_DIR, SAMPLE_DIR, MATERIALIZED_DIR, OUTPUT_DIR,
                 MODEL_DIR, METRIC_DIR, FIGURE_DIR, LOG_DIR, STATE_DIR):
        path.mkdir(parents=True, exist_ok=True)
        if PROJECT_DIR not in path.resolve().parents and path.resolve() != PROJECT_DIR:
            raise RuntimeError(f"Output path escapes landRandomStation: {path}")


def scenario_id(level: int, repeat: int, mode: str) -> str:
    return f"{mode}_d{level + 1:02d}_r{repeat + 1:02d}"
