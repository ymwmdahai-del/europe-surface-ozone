#!/usr/bin/env python3
"""Configuration for the nested simulated-site-spacing experiment."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
XGB_PROJECT_DIR = PROJECT_DIR.parent / "xgboostTrain"
if str(XGB_PROJECT_DIR) not in sys.path:
    sys.path.append(str(XGB_PROJECT_DIR))

# Re-export the immutable baseline contract used by xgboostTrain.data_access.
from importlib.util import module_from_spec, spec_from_file_location
_spec = spec_from_file_location("_baseline_config", XGB_PROJECT_DIR / "config.py")
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load baseline xgboostTrain/config.py")
_baseline = module_from_spec(_spec)
_spec.loader.exec_module(_baseline)

FEATURES = list(_baseline.FEATURES)
STATIC_FEATURES = list(_baseline.STATIC_FEATURES)
BASE_DYNAMIC_FEATURES = list(_baseline.BASE_DYNAMIC_FEATURES)
LAG_FEATURES = list(_baseline.LAG_FEATURES)
LAG_SOURCES = dict(_baseline.LAG_SOURCES)
TARGET_NAME = _baseline.TARGET_NAME
XGBOOST_PARAMS = dict(_baseline.XGBOOST_PARAMS)
START_DATE, END_DATE = _baseline.START_DATE, _baseline.END_DATE
GRID_ATOL = _baseline.GRID_ATOL
RANDOM_SEED = _baseline.RANDOM_SEED

# These deliberately point to the baseline read-only cache.
CACHE_DIR = XGB_PROJECT_DIR / "cache"
def month_cache(year: int, month: int) -> Path:
    return CACHE_DIR / "dynamic" / f"dynamic_features_{year}_{month:02d}.nc"
def slow_cache(year: int) -> Path:
    return CACHE_DIR / "slow" / f"slow_features_{year}.nc"

BASELINE_SPLITS = XGB_PROJECT_DIR / "outputs/splits/date_splits.csv"
BASELINE_METADATA = XGB_PROJECT_DIR / "outputs/models/model_metadata.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"
LOCAL_CACHE_DIR = PROJECT_DIR / "cache"
MASK_DIR = LOCAL_CACHE_DIR / "land_mask"
NETWORK_DIR = LOCAL_CACHE_DIR / "networks"
SAMPLE_DIR = LOCAL_CACHE_DIR / "scenario_samples"
MATERIALIZED_DIR = LOCAL_CACHE_DIR / "materialized"
MODEL_DIR = OUTPUT_DIR / "models"
METRIC_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
MAP_DIR = OUTPUT_DIR / "representative_maps"
LOG_DIR = OUTPUT_DIR / "logs"
STATE_DIR = OUTPUT_DIR / "state"

GRID_SHAPE = (420, 700)
LAT_RANGE = (30.05, 71.95)
LON_RANGE = (-24.95, 44.95)
LEGACY_N_DENSITIES = 40
N_DENSITIES = 44
N_REPEATS = 3
MIN_SITES = 20
# The first 40 levels are preserved exactly for compatibility with existing
# models.  Four additional levels extend the land-only network to full cover.
LEGACY_MAX_SITE_FRACTION = 0.20
MAX_SITE_FRACTION = 1.0
ADDITIONAL_LAND_FRACTIONS = (0.40, 0.60, 0.80, 1.0)
REPRESENTATIVE_INDICES = (0, 13, 26, 43)
REPRESENTATIVE_LABELS = ("extremely_sparse", "sparse", "moderate", "dense")
SPACING_METRIC = "nn_mean_km"
FULL_ESTIMATORS = 3000
PILOT_ESTIMATORS = 20
PILOT_DENSITY_INDICES = (0, 43)
PILOT_REPEATS = (0,)
PILOT_DAYS_PER_SPLIT = 2
EARTH_RADIUS_KM = 6371.0088
NATURAL_EARTH_RESOLUTION = "110m"
NATURAL_EARTH_CATEGORY = "cultural"
NATURAL_EARTH_NAME = "admin_0_countries"


def ensure_directories() -> None:
    for path in (LOCAL_CACHE_DIR, MASK_DIR, NETWORK_DIR, SAMPLE_DIR, MATERIALIZED_DIR,
                 MODEL_DIR, METRIC_DIR, FIGURE_DIR, MAP_DIR, LOG_DIR, STATE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def scenario_id(density_index: int, repeat: int, mode: str = "full") -> str:
    return f"{mode}_d{density_index + 1:02d}_r{repeat + 1:02d}"
