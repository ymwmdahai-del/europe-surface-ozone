#!/usr/bin/env python3
"""Select spatial station folds by matching held-out and European-land distances.

Every station in a 1-degree geographic cell is assigned to the same fold.  The
candidate whose held-station-to-training distance distribution best matches the
European *land-grid-to-training* distribution is retained.  This is a
location-only, KNNDM-inspired design; targets and model features are never used
while choosing folds.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
TROPOMI = CODE / "troopomiTrain"
SITE_FILE = CODE / "inflectionPoint/accuracyPoint/Europe/actual_monitor_sites_2023_2024.csv"
STATIC_FILE = CODE / "xgboostTrain/cache/static_features.nc"
TABLES = HERE / "outputs/tables"
FIGURES = HERE / "outputs/figures"
SEED = 20260923
N_FOLDS = 5
CELL_DEGREES = 1.0
DISTANCE_EDGES = np.array([0, 10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2500, np.inf])


def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))


def km(chord: np.ndarray) -> np.ndarray:
    return 2 * 6371.0088 * np.arcsin(np.clip(np.asarray(chord) / 2, 0, 1))


def nearest(query_lat: np.ndarray, query_lon: np.ndarray, train_lat: np.ndarray, train_lon: np.ndarray) -> np.ndarray:
    return km(cKDTree(xyz(train_lat, train_lon)).query(xyz(query_lat, query_lon), workers=-1)[0])


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    stations = list(csv.DictReader(SITE_FILE.open(encoding="utf-8")))
    # The collocation cache predates an appended monitor-site inventory update.
    # Retain only station indices represented by all model-ready satellite arrays.
    probe = next((TROPOMI / "cache/tropomi_station_daily").glob("TROPOMI_tc_o3_*.npz"))
    if probe is None:
        raise FileNotFoundError("No cached TROPOMI station collocation array found")
    with np.load(probe) as values:
        cached_station_count = int(values["value"].size)
    stations = stations[:cached_station_count]
    lat = np.array([float(row["latitude"]) for row in stations])
    lon = np.array([float(row["longitude"]) for row in stations])
    # A finite categorical land-cover value is the existing modelling domain's land mask.
    with xr.open_dataset(STATIC_FILE) as ds:
        land = np.isfinite(np.asarray(ds["landCover"].values))
        grid_lat, grid_lon = np.meshgrid(np.asarray(ds.lat.values), np.asarray(ds.lon.values), indexing="ij")
    glat, glon = grid_lat[land], grid_lon[land]
    cell_y = np.floor((lat - lat.min()) / CELL_DEGREES).astype(int)
    cell_x = np.floor((lon - lon.min()) / CELL_DEGREES).astype(int)
    labels = np.array([f"{y}:{x}" for y, x in zip(cell_y, cell_x)])
    cells, inverse = np.unique(labels, return_inverse=True)
    cell_lat = np.array([lat[inverse == i].mean() for i in range(len(cells))])
    cell_lon = np.array([lon[inverse == i].mean() for i in range(len(cells))])
    weights = np.bincount(inverse)
    best = None
    candidates = []
    # Multiple location-only partitions avoid accepting an arbitrary spatial k-means result.
    for candidate in range(48):
        model = KMeans(n_clusters=N_FOLDS, random_state=SEED + candidate, n_init=1)
        groups = model.fit_predict(xyz(cell_lat, cell_lon), sample_weight=weights)
        fold = groups[inverse]
        if np.any(np.bincount(fold, minlength=N_FOLDS) < 20):
            continue
        held, grid = [], []
        for k in range(N_FOLDS):
            train = fold != k
            held.append(nearest(lat[~train], lon[~train], lat[train], lon[train]))
            # A deterministic 1/20 land-grid sample keeps candidate selection inexpensive and reproducible.
            take = np.arange(glat.size) % 20 == k % 20
            grid.append(nearest(glat[take], glon[take], lat[train], lon[train]))
        held, grid = np.concatenate(held), np.concatenate(grid)
        ks = float(ks_2samp(held, grid).statistic)
        wd = float(wasserstein_distance(held, grid))
        score = ks + wd / 1000.0
        candidates.append({"candidate": candidate, "score": score, "ks": ks, "wasserstein_km": wd})
        if best is None or score < best[0]:
            best = score, fold, candidate
    if best is None:
        raise RuntimeError("No candidate produced all non-empty spatial folds")
    _, fold, chosen = best
    held, grid = [], []
    rows = []
    for k in range(N_FOLDS):
        train = fold != k
        hd = nearest(lat[~train], lon[~train], lat[train], lon[train])
        gd = nearest(glat, glon, lat[train], lon[train])
        held.append(hd); grid.append(gd)
        for i in np.flatnonzero(fold == k):
            rows.append({"station_index": int(i), "station_id": stations[i]["station_id"], "latitude": lat[i], "longitude": lon[i],
                         "country_a3": stations[i]["natural_earth_country_a3"], "spatial_cell": labels[i], "fold": int(k + 1),
                         "nearest_training_station_km": float(nearest(lat[i:i + 1], lon[i:i + 1], lat[train], lon[train])[0])})
    held, grid = np.concatenate(held), np.concatenate(grid)
    with (TABLES / "spatial_fold_assignment.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (TABLES / "fold_candidate_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(candidates[0])); writer.writeheader(); writer.writerows(candidates)
    counts = []
    for low, high in zip(DISTANCE_EDGES[:-1], DISTANCE_EDGES[1:]):
        label = f"{low:g}–{high:g}" if np.isfinite(high) else f"≥{low:g}"
        counts.append({"distance_bin_km": label, "lower_km": low, "upper_km": high,
                       "held_station_count": int(((held >= low) & (held < high)).sum()),
                       "land_grid_cell_count": int(((grid >= low) & (grid < high)).sum())})
    with (TABLES / "distance_coverage_by_bin.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(counts[0])); writer.writeheader(); writer.writerows(counts)
    ks = ks_2samp(held, grid)
    summary = {"seed": SEED, "n_folds": N_FOLDS, "spatial_cell_degrees": CELL_DEGREES, "chosen_candidate": chosen,
               "matching": {"KS_statistic": float(ks.statistic), "KS_pvalue": float(ks.pvalue), "wasserstein_km": float(wasserstein_distance(held, grid)),
                            "held_station_distance_range_km": [float(held.min()), float(held.max())], "land_grid_distance_range_km": [float(grid.min()), float(grid.max())],
                            "land_distance_above_station_coverage_km": [float(held.max()), float(grid.max())] if grid.max() > held.max() else None},
               "note": "Land grid uses finite landCover cells. Distance matching is design-based, not a test of prediction error."}
    (TABLES / "distance_matching_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    finite_edges = np.r_[DISTANCE_EDGES[:-1], max(DISTANCE_EDGES[-2] + 1, held.max() + 1, grid.max() + 1)]
    ax.hist(grid, bins=finite_edges, density=True, histtype="step", linewidth=2.2, color="#377eb8", label="European land grid → training station")
    ax.hist(held, bins=finite_edges, density=True, histtype="step", linewidth=2.2, color="#d95f02", label="Held station → training station")
    ax.set(xlabel="Nearest training-station distance (km)", ylabel="Probability density", title=f"KNNDM-style distance matching (KS = {ks.statistic:.3f}; W = {wasserstein_distance(held, grid):.1f} km)")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"01_validation_distance_coverage.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()