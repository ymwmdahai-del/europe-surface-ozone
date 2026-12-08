#!/usr/bin/env python3
"""Train the real-layout XGBoost reconstruction model."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import traceback

import numpy as np
from xgboost import XGBRegressor

from build_samples import build_samples
from common import feature_hash, setup_logging, sha256_file, write_json
from config import (FEATURES, FULL_ESTIMATORS, MODEL_DIR, PILOT_ESTIMATORS, SAMPLE_DIR,
                    SITE_DIR, XGBOOST_PARAMS)


def cuda_available(logger) -> bool:
    try:
        X = np.arange(4, dtype=np.float32)[:, None]; y = X.ravel()
        model = XGBRegressor(n_estimators=2, max_depth=1, tree_method="hist", device="cuda", n_jobs=1); model.fit(X, y); model.predict(X)
        return True
    except Exception as exc:
        logger.warning("CUDA unavailable; using CPU: %s", exc); return False


def load_split(mode: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted((SAMPLE_DIR / mode / split).glob("*.npz"))
    if not paths: raise FileNotFoundError(f"No {mode} {split} chunks")
    arrays_x, arrays_y = [], []
    for path in paths:
        with np.load(path) as data: arrays_x.append(data["X"]); arrays_y.append(data["y"])
    return np.concatenate(arrays_x), np.concatenate(arrays_y)


def train_model(mode: str = "pilot", device: str = "auto", force: bool = False,
                n_estimators: int | None = None, days_per_split: int | None = None) -> dict:
    logger = setup_logging("train_model"); build_samples(mode, days_per_split=days_per_split)
    model_path = MODEL_DIR / f"real_site_xgboost_{mode}.json"; metadata_path = MODEL_DIR / f"model_metadata_{mode}.json"
    requested_estimators = n_estimators or (PILOT_ESTIMATORS if mode == "pilot" else FULL_ESTIMATORS)
    if model_path.exists() and metadata_path.exists() and not force:
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (cached.get("sample_manifest_sha256") == sha256_file(SAMPLE_DIR / mode / "manifest.json")
                and cached.get("params", {}).get("n_estimators") == requested_estimators):
            return cached
    X_train, y_train = load_split(mode, "train"); X_valid, y_valid = load_split(mode, "valid")
    params = dict(XGBOOST_PARAMS); params["n_estimators"] = requested_estimators
    selected_device = "cuda" if device == "auto" and cuda_available(logger) else ("cpu" if device == "auto" else device)
    def fit(which):
        model = XGBRegressor(**params, device=which, early_stopping_rounds=min(100, max(5, params["n_estimators"] // 5)))
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False); return model
    fallback = None
    try: model = fit(selected_device)
    except Exception as exc:
        if selected_device != "cuda": raise
        fallback = {"reason": str(exc), "traceback": traceback.format_exc()}; selected_device = "cpu"; model = fit("cpu")
    model.save_model(model_path)
    manifest = SAMPLE_DIR / mode / "manifest.json"
    metadata = {"model": str(model_path), "mode": mode, "device": selected_device, "fallback": fallback, "params": params,
        "best_iteration": getattr(model, "best_iteration", None), "best_score": getattr(model, "best_score", None),
        "feature_order": FEATURES, "feature_order_sha256": feature_hash(FEATURES), "layout_sha256": sha256_file(SITE_DIR / "unique_grid_indices.npy"),
        "sample_manifest_sha256": sha256_file(manifest), "train_shape": list(X_train.shape), "valid_shape": list(X_valid.shape),
        "evaluation_history": model.evals_result(), "versions": {name: importlib.metadata.version(name) for name in ("xgboost", "numpy", "scikit-learn")}}
    write_json(metadata_path, metadata); logger.info("Saved %s", model_path); return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode", choices=("pilot", "full"), default="pilot"); parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto"); parser.add_argument("--n-estimators", type=int); parser.add_argument("--force", action="store_true"); args = parser.parse_args()
    if args.mode == "full" and args.n_estimators is not None: parser.error("full mode fixes 3000 estimators")
    train_model(args.mode, args.device, args.force, args.n_estimators); return 0


if __name__ == "__main__": raise SystemExit(main())
