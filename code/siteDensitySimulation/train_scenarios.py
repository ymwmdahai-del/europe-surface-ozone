#!/usr/bin/env python3
"""Materialize prefix samples and train resumable fixed-round XGBoost scenarios."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from xgboost import XGBRegressor

from build_scenario_samples import build_repeat
from common import feature_hash, parse_int_list, selected_design, setup_logging, write_json
from config import (FEATURES, FULL_ESTIMATORS, MATERIALIZED_DIR, MODEL_DIR, NETWORK_DIR,
                    PILOT_ESTIMATORS, RANDOM_SEED, SAMPLE_DIR, XGBOOST_PARAMS, scenario_id)
from generate_networks import generate


def density_counts() -> dict[tuple[int, int], int]:
    generate(); result = {}
    with (NETWORK_DIR / "density_manifest.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream): result[(int(row["density_index"]) - 1, int(row["repeat"]) - 1)] = int(row["site_count"])
    return result


def materialize(mode: str, density: int, repeat: int, force: bool = False) -> tuple[dict[str, Path], dict[str, int]]:
    sid = scenario_id(density, repeat, mode); root = MATERIALIZED_DIR / sid; marker = root / "complete.json"
    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        paths = {f"{name}_{split}": root / f"{name}_{split}.npy" for split in ("train", "valid") for name in ("X", "y")}
        if all(path.is_file() for path in paths.values()):
            return paths, meta["samples"]
    # Shared daily chunks are rebuilt only by the explicit ``samples --force``
    # stage.  Forcing one model must not reread every source day (potentially
    # 120 times during a full forced retrain).
    build_repeat(repeat, mode); count = density_counts()[(density, repeat)]
    sequence = np.load(NETWORK_DIR / f"repeat_{repeat + 1:02d}_sequence.npy")[:count]
    selected = np.zeros(420 * 700, bool); selected[sequence] = True
    source = SAMPLE_DIR / mode / f"repeat_{repeat + 1:02d}"
    root.mkdir(parents=True, exist_ok=True); samples = {}; paths = {}
    for split in ("train", "valid"):
        chunks = sorted((source / split).glob("*.npz")); n = 0
        for chunk in chunks:
            with np.load(chunk) as data: n += int(selected[data["cells"]].sum())
        if n == 0: raise ValueError(f"No {split} samples for {sid}")
        Xp, yp = root / f"X_{split}.npy", root / f"y_{split}.npy"
        Xout = open_memmap(Xp, mode="w+", dtype=np.float32, shape=(n, len(FEATURES))); yout = open_memmap(yp, mode="w+", dtype=np.float32, shape=(n,)); offset = 0
        for chunk in chunks:
            with np.load(chunk) as data:
                keep = selected[data["cells"]]; m = int(keep.sum()); Xout[offset:offset+m] = data["X"][keep]; yout[offset:offset+m] = data["y"][keep]; offset += m
        Xout.flush(); yout.flush(); del Xout, yout; samples[split] = n; paths.update({f"X_{split}": Xp, f"y_{split}": yp})
    write_json(marker, {"scenario_id": sid, "site_count": count,
                        "network_signature": hashlib.sha256(sequence.tobytes()).hexdigest(),
                        "samples": samples}); return paths, samples


def cuda_available() -> bool:
    try:
        X = np.arange(8, dtype=np.float32).reshape(-1, 1); y = X.ravel()
        XGBRegressor(n_estimators=1, max_depth=1, tree_method="hist", device="cuda", n_jobs=1).fit(X, y, verbose=False)
        return True
    except Exception: return False


def train_one(mode: str, density: int, repeat: int, device_request: str = "auto", force: bool = False, estimators: int | None = None) -> dict:
    sid = scenario_id(density, repeat, mode); out = MODEL_DIR / sid; complete = out / "complete.json"
    if complete.exists() and not force: return json.loads(complete.read_text(encoding="utf-8"))
    if force:
        complete.unlink(missing_ok=True)
    paths, samples = materialize(mode, density, repeat, force=force)
    Xtr = np.load(paths["X_train"], mmap_mode="r"); ytr = np.load(paths["y_train"], mmap_mode="r"); Xva = np.load(paths["X_valid"], mmap_mode="r"); yva = np.load(paths["y_valid"], mmap_mode="r")
    params = dict(XGBOOST_PARAMS); params["n_estimators"] = estimators or (PILOT_ESTIMATORS if mode == "pilot" else FULL_ESTIMATORS); params["random_state"] = RANDOM_SEED
    device = ("cuda" if cuda_available() else "cpu") if device_request == "auto" else device_request
    fallback = None; started = time.time()
    def fit(dev):
        model = XGBRegressor(**params, device=dev)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=25 if mode == "full" else False)
        return model
    try: model = fit(device)
    except Exception as exc:
        if device != "cuda": raise
        fallback = {"reason": str(exc), "traceback": traceback.format_exc()}; device = "cpu"; model = fit(device)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.json"
    tmp = out / "model.tmp.json"
    model.save_model(tmp)
    tmp.replace(model_path)
    metadata = {"scenario_id": sid, "mode": mode, "density_index": density + 1, "repeat": repeat + 1,
                "site_count": density_counts()[(density, repeat)], "samples": samples, "device": device, "fallback": fallback,
                "params": params, "feature_order": FEATURES, "feature_order_sha256": feature_hash(FEATURES),
                "training_seconds": time.time() - started, "evaluation_history": model.evals_result(),
                "versions": {x: importlib.metadata.version(x) for x in ("xgboost", "numpy")}, "model": str(model_path)}
    write_json(out / "metadata.json", metadata); write_json(complete, metadata); return metadata


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--mode", choices=("pilot", "full"), default="pilot"); p.add_argument("--levels", help="1-based station-spacing level list"); p.add_argument("--densities", help=argparse.SUPPRESS); p.add_argument("--repeats", help="1-based comma list"); p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto"); p.add_argument("--n-estimators", type=int); p.add_argument("--force", action="store_true"); a = p.parse_args()
    if a.levels and a.densities: p.error("use only --levels")
    design = selected_design(a.mode, parse_int_list(a.levels or a.densities, True), parse_int_list(a.repeats, True)); logger = setup_logging("train_scenarios")
    for d, r in design:
        try: result = train_one(a.mode, d, r, a.device, a.force, a.n_estimators); logger.info("Completed %s device=%s", result["scenario_id"], result["device"])
        except Exception: logger.exception("Scenario failed: d=%d r=%d", d + 1, r + 1); raise
    return 0
if __name__ == "__main__": raise SystemExit(main())
