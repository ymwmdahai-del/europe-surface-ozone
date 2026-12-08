#!/usr/bin/env python3
"""Write separate MAE-plateau and local-slope figures from the saved analysis tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "mae_spacing_platform_local_slopes.csv"
DEFAULT_SUMMARY = HERE / "mae_spacing_platform_summary.json"
DEFAULT_ACTUAL_MATCH = HERE.parent / "actual_site_density_match/actual_site_density_match.json"


def read_data(path: Path) -> dict[str, np.ndarray]:
    required = {
        "density_index", "site_count", "spacing_km", "q_minus_log10_spacing",
        "mae_mean", "mae_sd", "smoothed_mae", "absolute_local_slope",
    }
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or required - set(rows[0]):
        missing = sorted(required - set(rows[0] if rows else {}))
        raise ValueError(f"Missing required columns: {missing}")

    data = {
        key: np.asarray([float(row[key]) for row in rows], dtype=float)
        for key in required - {"density_index", "site_count"}
    }
    data["density_index"] = np.asarray([int(row["density_index"]) for row in rows], dtype=int)
    data["site_count"] = np.asarray([int(row["site_count"]) for row in rows], dtype=int)
    if not all(np.isfinite(values).all() for values in data.values()):
        raise ValueError("The platform-analysis table contains non-finite values")
    if np.any(data["spacing_km"] <= 0):
        raise ValueError("Station spacing must be positive")
    return data


def configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 11})
    return plt


def save(fig, output: Path, stem: str) -> None:
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=300 if extension == "png" else None)


def plot_mae_curve(data: dict[str, np.ndarray], onset: dict, actual_match: dict, output: Path) -> None:
    """Draw the spacing-MAE curve using the original physical spacing x-axis."""
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    spacing = data["spacing_km"]
    mean = data["mae_mean"]
    sd = data["mae_sd"]
    onset_spacing = float(onset["station_spacing_km"])
    onset_mae = float(onset["smoothed_mae"])
    actual_index = int(actual_match["matched_density_level"])
    actual_row = np.flatnonzero(data["density_index"] == actual_index)
    if actual_row.size != 1:
        raise ValueError(f"Expected exactly one curve row for matched density level {actual_index}")
    actual_position = int(actual_row[0])
    actual_spacing = float(data["spacing_km"][actual_position])
    actual_mae = float(data["mae_mean"][actual_position])
    if not np.isclose(actual_spacing, float(actual_match["matched_mean_nearest_neighbor_spacing_km"]), rtol=0, atol=1e-6):
        raise ValueError("Actual-site density match spacing does not match the plateau curve data")

    ax.axvspan(spacing.min(), onset_spacing, color="#dcead8", alpha=0.55, label="Plateau region", zorder=0)
    ax.fill_between(spacing, mean - sd, mean + sd, color="#8ba9c8", alpha=0.22, label="Mean ± 1 SD", zorder=1)
    ax.scatter(spacing, mean, s=32, color="#5b84b1", edgecolors="white", linewidths=0.45,
               label="Observed mean MAE", zorder=3)
    ax.plot(spacing, data["smoothed_mae"], color="#174a78", lw=2.8,
            label="GCV cubic smoothing spline", zorder=4)
    ax.axvline(onset_spacing, color="#d62728", ls="--", lw=1.8, zorder=5)
    ax.scatter([onset_spacing], [onset_mae], marker="*", s=270, color="#d62728",
               edgecolors="white", linewidths=0.8, label="Plateau onset", zorder=6)
    ax.scatter([actual_spacing], [actual_mae], marker="D", s=95, color="#f28e2b",
               edgecolors="#202020", linewidths=0.9, label="Real-site density match", zorder=7)

    # Use data coordinates in the empty area above the curve so the box never covers it.
    ax.annotate(
        f"Plateau onset (level {int(onset['density_index'])})\n"
        f"{onset_spacing:.1f} km; {int(onset['site_count']):,} sites\n"
        f"MAE = {onset_mae:.3f} µg m⁻³",
        xy=(onset_spacing, onset_mae), xytext=(160, 6.22), textcoords="data",
        ha="left", va="bottom", color="#8b1a1a",
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#d62728", "alpha": 0.96},
        zorder=7,
    )
    ax.annotate(
        f"Real-site density match (level {actual_index})\n"
        f"{actual_spacing:.1f} km; {int(actual_match['matched_simulated_site_count']):,} sites\n"
        f"MAE = {actual_mae:.3f} µg m⁻³",
        xy=(actual_spacing, actual_mae), xytext=(850, 5.76), textcoords="data",
        ha="left", va="bottom", color="#8a4b08",
        arrowprops={"arrowstyle": "->", "color": "#e67e22", "lw": 1.3,
                "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#e67e22", "alpha": 0.97},
        zorder=8,
    )
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Average nearest-neighbor station spacing (km; log scale, reversed)")
    ax.set_ylabel("All-European-land MAE (µg m⁻³)")
    ax.set_title("MAE plateau onset from a smoothed local-slope criterion")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    save(fig, output, "mae_spacing_plateau_onset")
    plt.close(fig)


def plot_local_slope(data: dict[str, np.ndarray], onset: dict, threshold: float, output: Path) -> None:
    """Draw the local-slope diagnostic in its own figure."""
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    q = data["q_minus_log10_spacing"]
    onset_q = float(onset["q_minus_log10_spacing"])
    onset_slope = float(onset["absolute_local_slope"])

    ax.axvspan(onset_q, q.max(), color="#dcead8", alpha=0.55, label="Plateau region", zorder=0)
    ax.plot(q, data["absolute_local_slope"], "o-", color="#f28e2b", lw=2.2, ms=5.5,
            markeredgecolor="white", markeredgewidth=0.6, label=r"$|g'(q)|$", zorder=3)
    ax.axhline(threshold, color="#d62728", ls="--", lw=1.7,
               label=f"10% threshold = {threshold:.3f}")
    ax.axvline(onset_q, color="#d62728", ls="--", lw=1.7)
    ax.scatter([onset_q], [onset_slope], marker="*", s=220, color="#d62728",
               edgecolors="white", linewidths=0.8, label="Plateau onset", zorder=5)
    ax.set_xlabel(r"$q = -\log_{10}(d)$  (rightward = denser station network)")
    ax.set_ylabel(r"$|g'(q)|$")
    ax.set_title("Smoothed local-slope diagnostic for MAE plateau onset")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    save(fig, output, "mae_spacing_plateau_local_slope")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--actual-match", type=Path, default=DEFAULT_ACTUAL_MATCH,
                        help="JSON summary of the real-site density-matched spacing level")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()

    data = read_data(args.data)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    actual_match = json.loads(args.actual_match.read_text(encoding="utf-8"))
    onset = summary["platform_onset"]
    threshold = float(summary["slope_threshold_dmae_dq"])
    args.output.mkdir(parents=True, exist_ok=True)
    plot_mae_curve(data, onset, actual_match, args.output)
    plot_local_slope(data, onset, threshold, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
