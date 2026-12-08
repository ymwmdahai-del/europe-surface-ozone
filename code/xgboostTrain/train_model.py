#!/usr/bin/env python3
"""Train XGBoost with automatic CUDA detection and CPU fallback."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import traceback

import numpy as np
from xgboost import XGBRegressor

from config import FEATURES, MODEL_DIR, SAMPLE_DIR, XGBOOST_PARAMS, ensure_directories
from utils import setup_logging, write_json


def cuda_available(logger) -> bool:
    try:
        X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
        y = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        probe = XGBRegressor(n_estimators=2, max_depth=1, tree_method="hist", device="cuda", n_jobs=1)
        probe.fit(X, y, verbose=False)
        probe.predict(X)
        logger.info("XGBoost CUDA probe passed")
        return True
    except Exception as exc:
        logger.warning("XGBoost CUDA probe failed; CPU fallback: %s", exc)
        return False


def train(device: str, X_train, y_train, X_valid, y_valid, params: dict):
    model = XGBRegressor(**params, device=device, early_stopping_rounds=100)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=25)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--max-depth", type=int)
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("train_model", MODEL_DIR.parent / "logs")
    X_train = np.load(SAMPLE_DIR / "X_train.npy", mmap_mode="r")
    y_train = np.load(SAMPLE_DIR / "y_train.npy", mmap_mode="r")
    X_valid = np.load(SAMPLE_DIR / "X_valid.npy", mmap_mode="r")
    y_valid = np.load(SAMPLE_DIR / "y_valid.npy", mmap_mode="r")
    if X_train.shape[1] != len(FEATURES):
        raise ValueError(f"Feature count mismatch: matrix={X_train.shape[1]} config={len(FEATURES)}")
    params = dict(XGBOOST_PARAMS)
    if args.n_estimators:
        params["n_estimators"] = args.n_estimators
    if args.max_depth:
        params["max_depth"] = args.max_depth
    device = args.device
    if device == "auto":
        device = "cuda" if cuda_available(logger) else "cpu"
    fallback = None
    logger.info("Training samples=%s validation=%s features=%d device=%s", X_train.shape, X_valid.shape, len(FEATURES), device)
    try:
        model = train(device, X_train, y_train, X_valid, y_valid, params)
    except Exception as exc:
        if device != "cuda":
            raise
        fallback = {"reason": str(exc), "traceback": traceback.format_exc()}
        logger.exception("CUDA training failed; restarting on CPU")
        device = "cpu"
        model = train(device, X_train, y_train, X_valid, y_valid, params)
    model_path = MODEL_DIR / "surface_o3_xgboost.json"
    model.save_model(model_path)
    evaluation = model.evals_result()
    feature_hash = hashlib.sha256("\n".join(FEATURES).encode()).hexdigest()
    metadata = {
        "model": str(model_path), "device": device, "fallback": fallback,
        "params": params, "best_iteration": getattr(model, "best_iteration", None),
        "best_score": getattr(model, "best_score", None), "feature_order": FEATURES,
        "feature_order_sha256": feature_hash, "train_shape": list(X_train.shape),
        "valid_shape": list(X_valid.shape), "versions": {
            name: importlib.metadata.version(name) for name in ("xgboost", "scikit-learn", "numpy")
        }, "evaluation_history": evaluation,
    }
    write_json(MODEL_DIR / "model_metadata.json", metadata)
    logger.info("Saved model: %s best_iteration=%s", model_path, metadata["best_iteration"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
