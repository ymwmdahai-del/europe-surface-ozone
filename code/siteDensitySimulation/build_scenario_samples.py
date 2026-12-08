#!/usr/bin/env python3
"""Cache each repeat's maximum-network train/valid samples as daily chunks."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from common import load_feature_store, parse_int_list, read_splits, setup_logging, write_json
from config import FEATURES, NETWORK_DIR, PILOT_DAYS_PER_SPLIT, SAMPLE_DIR
from generate_networks import generate


def build_repeat(repeat: int, mode: str, force: bool = False, days_per_split: int | None = None) -> dict:
    generate(); out_dir = SAMPLE_DIR / mode / f"repeat_{repeat + 1:02d}"
    manifest_path = out_dir / "manifest.json"
    sequence = np.load(NETWORK_DIR / f"repeat_{repeat + 1:02d}_sequence.npy")
    if mode == "pilot":
        from config import PILOT_DENSITY_INDICES
        import csv
        with (NETWORK_DIR / "density_manifest.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        maximum = max(int(r["site_count"]) for r in rows if int(r["repeat"]) == repeat + 1 and int(r["density_index"]) - 1 in PILOT_DENSITY_INDICES)
        sequence = sequence[:maximum]
    network_signature = hashlib.sha256(sequence.tobytes()).hexdigest()
    if manifest_path.exists() and not force:
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (cached.get("maximum_sites") == int(sequence.size)
                and cached.get("network_signature") == network_signature):
            return cached
        # The old 20% cache does not contain samples for the newly appended
        # land-only spacing levels, so it must not be silently reused.
        shutil.rmtree(out_dir)
    site_lookup = np.zeros(420 * 700, dtype=bool); site_lookup[sequence] = True
    splits = read_splits(); limit = days_per_split if days_per_split is not None else (PILOT_DAYS_PER_SPLIT if mode == "pilot" else None)
    summary = {"mode": mode, "repeat": repeat + 1, "maximum_sites": int(sequence.size),
               "network_signature": network_signature, "features": FEATURES, "splits": {}}
    FeatureStore = load_feature_store()
    with FeatureStore() as store:
        for split in ("train", "valid"):
            days = splits[split][:limit] if limit else splits[split]
            split_dir = out_dir / split; split_dir.mkdir(parents=True, exist_ok=True)
            total = 0; chunks = []
            for day in days:
                path = split_dir / f"{day.isoformat()}.npz"
                if path.exists() and not force:
                    with np.load(path) as old: count = int(old["y"].size)
                else:
                    X, y, valid = store.matrix(day); cells = np.flatnonzero(valid & site_lookup)
                    # Cells are stored explicitly; scenarios are filtered by rank during materialization.
                    tmp = path.with_suffix(".npz.tmp")
                    with tmp.open("wb") as stream:
                        np.savez(stream, X=X[cells].astype(np.float32, copy=False), y=y[cells].astype(np.float32, copy=False), cells=cells.astype(np.int32), date=np.datetime64(day.isoformat(), "D"))
                    tmp.replace(path); count = cells.size
                total += count; chunks.append({"date": day.isoformat(), "path": str(path), "samples": count})
            summary["splits"][split] = {"days": len(days), "samples": total, "chunks": chunks}
    write_json(manifest_path, summary); return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--mode", choices=("pilot", "full"), default="pilot"); p.add_argument("--repeats"); p.add_argument("--days-per-split", type=int); p.add_argument("--force", action="store_true"); a = p.parse_args()
    repeats = parse_int_list(a.repeats, one_based=True) or ([0] if a.mode == "pilot" else list(range(3)))
    logger = setup_logging("build_scenario_samples")
    for repeat in repeats:
        result = build_repeat(repeat, a.mode, a.force, a.days_per_split); logger.info("repeat=%d samples=%s", repeat + 1, {k:v["samples"] for k,v in result["splits"].items()})
    return 0
if __name__ == "__main__": raise SystemExit(main())
