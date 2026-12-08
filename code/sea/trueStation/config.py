#!/usr/bin/env python3
"""Immutable configuration for module 2: ocean transfer and British Isles holdout."""
from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CODE_DIR = PROJECT_DIR.parents[1]
XGB_DIR = CODE_DIR / "xgboostTrain"
EUROPE_DIR = CODE_DIR / "inflectionPoint" / "accuracyPoint" / "Europe"
for path in (XGB_DIR, EUROPE_DIR):
    if str(path) not in sys.path:
        sys.path.append(str(path))

_spec = spec_from_file_location("_module2_baseline_config", XGB_DIR / "config.py")
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load xgboostTrain/config.py")
_base = module_from_spec(_spec)
_spec.loader.exec_module(_base)

FEATURES = list(_base.FEATURES)
STATIC_FEATURES = list(_base.STATIC_FEATURES)
BASE_DYNAMIC_FEATURES = list(_base.BASE_DYNAMIC_FEATURES)
LAG_FEATURES = list(_base.LAG_FEATURES)
LAG_SOURCES = dict(_base.LAG_SOURCES)
TARGET_NAME = _base.TARGET_NAME
XGBOOST_PARAMS = dict(_base.XGBOOST_PARAMS)
RANDOM_SEED = _base.RANDOM_SEED
GRID_ATOL = _base.GRID_ATOL
START_DATE, END_DATE = _base.START_DATE, _base.END_DATE
SHARED_FEATURES = [name for name in FEATURES if name not in {
    "elevation", "LC_forest", "LC_shrub", "LC_grass", "LC_wetland", "LC_crop",
    "LC_urban", "LC_barren", "LC_water", "landCover", "MODIS_NDVI", "VIIRS_NTL", "Population",
}]

BASELINE_CACHE = XGB_DIR / "cache"
BASELINE_SPLITS = XGB_DIR / "outputs" / "splits" / "date_splits.csv"
STATIC_CACHE = BASELINE_CACHE / "static_features.nc"
ACTUAL_SITE_CSV = EUROPE_DIR / "actual_monitor_sites_2023_2024.csv"
MONITOR_PATH = CODE_DIR.parent / "data" / "monitorSite" / "EU_monitor_hourly_O3_combined.nc"

def month_cache(year: int, month: int) -> Path:
    return BASELINE_CACHE / "dynamic" / f"dynamic_features_{year}_{month:02d}.nc"

def slow_cache(year: int) -> Path:
    return BASELINE_CACHE / "slow" / f"slow_features_{year}.nc"

CACHE_DIR = PROJECT_DIR / "cache"
DOMAIN_DIR = CACHE_DIR / "domains"
SITE_DIR = CACHE_DIR / "sites"
SAMPLE_DIR = CACHE_DIR / "samples"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
METRIC_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"
STATE_DIR = OUTPUT_DIR / "state"
HOLDOUT_COUNTRIES = ("GBR", "IRL")
CONTROL_REGIONS = {"france": ("FRA",), "scandinavia": ("NOR", "SWE", "FIN", "DNK")}
ADAPTATION_LEVELS = ("0", "1", "2", "5", "10", "20", "50pct", "100pct")
BUFFER_KM = (100, 200, 300)
DISTANCE_EDGES_KM = (0, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2500)
BOOTSTRAP_REPLICATES = 1000
PILOT_DAYS_PER_SPLIT = 2
PILOT_ESTIMATORS = 20
FULL_ESTIMATORS = 3000
NATURAL_EARTH_RESOLUTION = "10m"
EARTH_RADIUS_KM = 6371.0088


def ensure_directories() -> None:
    roots = (CACHE_DIR, DOMAIN_DIR, SITE_DIR, SAMPLE_DIR, OUTPUT_DIR, MODEL_DIR,
             METRIC_DIR, FIGURE_DIR, LOG_DIR, STATE_DIR)
    for path in roots:
        path.mkdir(parents=True, exist_ok=True)
        if PROJECT_DIR not in path.resolve().parents and path.resolve() != PROJECT_DIR:
            raise RuntimeError(f"Output path escapes trueStation: {path}")
