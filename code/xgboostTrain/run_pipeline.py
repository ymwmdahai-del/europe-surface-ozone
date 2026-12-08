#!/usr/bin/env python3
"""Run selected stages of the surface-O3 XGBoost workflow."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "audit": ["audit_inputs.py"],
    "static": ["preprocess_static.py"],
    "dynamic": ["preprocess_dynamic.py"],
    "remote": ["preprocess_remote_sensing.py"],
    "samples": ["build_samples.py"],
    "train": ["train_model.py"],
    "evaluate": ["evaluate_and_plot.py"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", metavar="STAGE", help="Default: all stages in dependency order")
    parser.add_argument("--overwrite", action="store_true", help="Forward overwrite to preprocessing stages")
    args = parser.parse_args()
    stages = args.stages or list(STAGES)
    unknown = set(stages) - STAGES.keys()
    if unknown:
        parser.error(f"unknown stages: {sorted(unknown)}")
    for stage in stages:
        command = [sys.executable, str(ROOT / STAGES[stage][0])]
        if args.overwrite and stage in {"static", "dynamic", "remote"}:
            command.append("--overwrite")
        print(f"\n=== {stage}: {' '.join(command)} ===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
