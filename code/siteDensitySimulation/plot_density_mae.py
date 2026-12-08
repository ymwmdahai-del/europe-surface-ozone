#!/usr/bin/env python3
"""Aggregate repeat metrics and draw the unsmoothed spacing-MAE curve."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from common import write_csv, write_json
from config import (FIGURE_DIR, METRIC_DIR, N_DENSITIES, N_REPEATS,
                    REPRESENTATIVE_INDICES, SPACING_METRIC)
from evaluate_scenarios import collect

T95_DF2 = 4.302652729911275


def aggregate(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows: grouped[int(row["density_index"])].append(row)
    result = []
    for level in sorted(grouped):
        group = grouped[level]; values = np.asarray([float(x["MAE"]) for x in group]); n = values.size
        sd = float(values.std(ddof=1)) if n > 1 else float("nan"); half = T95_DF2 * sd / np.sqrt(n) if n == 3 else float("nan")
        result.append({"density_index": level, "site_count": int(group[0]["site_count"]),
                       "sites_per_10000_km2": float(group[0]["sites_per_10000_km2"]),
                       "nn_mean_km": float(np.mean([float(x[SPACING_METRIC]) for x in group])),
                       "n_repeats": n, "MAE_mean": float(values.mean()), "MAE_sd": sd, "MAE_min": float(values.min()), "MAE_max": float(values.max()),
                       "MAE_ci95_low": float(values.mean() - half), "MAE_ci95_high": float(values.mean() + half),
                       **{f"MAE_repeat_{i+1}": float(next((x["MAE"] for x in group if int(x["repeat"]) == i+1), np.nan)) for i in range(3)}})
    return result


def plot(mode: str) -> list[dict]:
    rows = collect(mode)
    if not rows: raise ValueError(f"No {mode} scenario metrics")
    if mode == "full":
        keys = {(int(row["density_index"]), int(row["repeat"])) for row in rows}
        expected = {(density, repeat) for density in range(1, N_DENSITIES + 1)
                    for repeat in range(1, N_REPEATS + 1)}
        missing = sorted(expected - keys)
        duplicates = len(rows) - len(keys)
        if missing or duplicates:
            raise ValueError(
                f"Full curve requires exactly {N_DENSITIES * N_REPEATS} unique spacing scenarios; "
                f"missing={len(missing)} duplicates={duplicates}. Finish evaluation before plotting."
            )
    summary = aggregate(rows)
    write_csv(METRIC_DIR / f"spacing_mae_summary_{mode}.csv", summary)
    write_json(METRIC_DIR / f"spacing_mae_summary_{mode}.json", summary)
    write_csv(METRIC_DIR / f"density_mae_summary_{mode}.csv", summary)
    write_json(METRIC_DIR / f"density_mae_summary_{mode}.json", summary)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    for repeat in sorted({int(r["repeat"]) for r in rows}):
        rr = sorted((r for r in rows if int(r["repeat"]) == repeat), key=lambda x:int(x["density_index"]))
        ax.plot([float(x[SPACING_METRIC]) for x in rr], [float(x["MAE"]) for x in rr], "o-", alpha=.28, lw=1, ms=3, label=f"Repeat {repeat}")
    x = np.array([r[SPACING_METRIC] for r in summary]); y = np.array([r["MAE_mean"] for r in summary]); lo = np.array([r["MAE_ci95_low"] for r in summary]); hi = np.array([r["MAE_ci95_high"] for r in summary])
    ax.plot(x, y, "o-", color="black", lw=2, ms=4, label="Repeat mean (unsmoothed)")
    if np.isfinite(lo).any(): ax.fill_between(x, lo, hi, color="black", alpha=.14, label="95% t interval (n=3)")
    for idx, label in zip(REPRESENTATIVE_INDICES, ("Extremely sparse", "Sparse", "Moderate", "Dense")):
        match = next((r for r in summary if int(r["density_index"]) == idx + 1), None)
        if match: ax.annotate(label, (match[SPACING_METRIC], match["MAE_mean"]), xytext=(4, 7), textcoords="offset points", fontsize=8)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xlabel("Average nearest-neighbor station spacing (km; log scale, reversed)"); ax.set_ylabel("All-European-land MAE (µg m⁻³)"); ax.set_title(f"Station-spacing experiment ({mode}; MAE excludes ocean)"); ax.grid(True, which="both", alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(FIGURE_DIR / f"spacing_mae_{mode}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig); return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--mode", choices=("pilot", "full"), default="pilot"); a=p.parse_args(); plot(a.mode); return 0
if __name__ == "__main__": raise SystemExit(main())
