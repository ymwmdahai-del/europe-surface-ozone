#!/usr/bin/env python3
"""Repeated random whole-station holdout for a descriptive Europe station-error map.

This deliberately differs from the primary KNNDM-style spatial-block validation:
all sites have an equal random probability of being withheld.  It is useful for
map coverage and ordinary random-station interpolation, but is not presented as
spatial-extrapolation accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
TROPOMI = CODE / "troopomiTrain"
sys.path.insert(0, str(TROPOMI))
from common import read_date_splits  # noqa: E402
from config import FEATURES, RANDOM_SEED, XGBOOST_PARAMS  # noqa: E402

CACHE = HERE / "outputs/cache/all_station_samples.npz"
TABLES = HERE / "outputs/tables"
FIGS = HERE / "outputs/figures"
FOLDS = TABLES / "spatial_fold_assignment.csv"
SEED = 20260923


def fit_predict(Xtr, ytr, Xva, yva, Xte, seed, estimators):
    params = dict(XGBOOST_PARAMS)
    params.update(n_estimators=estimators, random_state=seed, n_jobs=56, tree_method="hist")
    model = XGBRegressor(**params, early_stopping_rounds=80)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model.predict(Xte).astype(np.float32)


def metric(y, p):
    residual = p - y
    return {"N": int(len(y)), "MAE": float(np.mean(abs(residual))), "Bias": float(np.mean(residual)), "RMSE": float(np.sqrt(np.mean(residual**2))), "R2": float(r2_score(y, p))}


def draw(stations: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), subplot_kw={"projection": ccrs.PlateCarree()})
    for ax, key, cmap, title in zip(axes, ["MAE", "Bias"], ["magma_r", "coolwarm"], ["Random whole-station holdout MAE", "Random whole-station holdout bias (prediction − observation)"]):
        limit = np.nanmax(abs(stations.Bias)) if key == "Bias" else None
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#4a4a4a", linewidth=.55, zorder=2)
        ax.coastlines(resolution="50m", color="#4a4a4a", linewidth=.5, zorder=2)
        points = ax.scatter(stations.longitude, stations.latitude, c=stations[key], s=18 + 1.5 * np.sqrt(stations.valid_test_days), cmap=cmap, vmin=-limit if key == "Bias" else None, vmax=limit, edgecolor="k", linewidth=.15, transform=ccrs.PlateCarree(), zorder=3)
        ax.set_extent([-24, 34, 31, 71.2], crs=ccrs.PlateCarree())
        ax.set(title=title, xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, linewidth=.45, color="#b0b0b0", alpha=.45)
        fig.colorbar(points, ax=ax, label=f"{key} (µg m⁻³)")
    fig.text(.5, .01, "Each station is predicted only in one random whole-station holdout repeat (five repeats total).\nThis random-station map is not a spatial-block extrapolation validation result.", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout(rect=(0, .07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"07_random_whole_station_mae_bias_map.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=.20)
    parser.add_argument("--estimators", type=int, default=700)
    args = parser.parse_args()
    for path in (TABLES, FIGS): path.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(CACHE, allow_pickle=False))
    meta = pd.read_csv(FOLDS).sort_values("station_index")
    station_ids = meta.station_index.values
    rng = np.random.default_rng(SEED + 501)
    # Partition stations across random repeats: every station gets exactly one out-of-sample prediction.
    shuffled = rng.permutation(station_ids)
    assignments = np.empty(len(station_ids), dtype=int)
    assignments[shuffled] = np.arange(len(station_ids)) % args.repeats
    assignment = pd.DataFrame({"station_index": station_ids, "random_holdout_repeat": assignments + 1})
    assignment.to_csv(TABLES / "random_whole_station_assignment.csv", index=False)
    station_repeat = assignment.set_index("station_index").random_holdout_repeat.to_dict()
    sample_repeat = np.array([station_repeat[int(s)] for s in data["station"]])
    date_splits = read_date_splits()
    validation_dates = np.asarray(date_splits["valid"], dtype="datetime64[D]")
    predictions = []
    for repeat in range(1, args.repeats + 1):
        test = sample_repeat == repeat
        train = ~test
        valid = train & np.isin(data["date"], validation_dates)
        fitting = train & ~np.isin(data["date"], validation_dates)
        p = fit_predict(data["X"][fitting], data["y"][fitting], data["X"][valid], data["y"][valid], data["X"][test], SEED + repeat, args.estimators)
        predictions.append(pd.DataFrame({"date": data["date"][test], "station_index": data["station"][test], "random_holdout_repeat": repeat, "observed_o3": data["y"][test], "predicted_o3": p}))
        print(f"finished random whole-station repeat {repeat}/{args.repeats}: {test.sum():,} records", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(TABLES / "random_whole_station_predictions.csv.gz", index=False, compression="gzip")
    overall = metric(pred.observed_o3.values, pred.predicted_o3.values)
    pd.DataFrame([{**overall, "test_station_count": int(pred.station_index.nunique()), "repeats": args.repeats, "assignment": "random non-overlapping whole-station partition; each station withheld exactly once", "caveat": "not spatial-block extrapolation validation"}]).to_csv(TABLES / "random_whole_station_metrics.csv", index=False)
    station = pred.groupby("station_index", as_index=False).apply(lambda g: pd.Series({"valid_test_days": g.date.nunique(), "N": len(g), "MAE": abs(g.predicted_o3 - g.observed_o3).mean(), "Bias": (g.predicted_o3 - g.observed_o3).mean(), "RMSE": np.sqrt(np.mean((g.predicted_o3 - g.observed_o3) ** 2))})).reset_index(drop=True)
    station = station.merge(meta[["station_index", "station_id", "latitude", "longitude", "country_a3"]], on="station_index", validate="one_to_one")
    station.to_csv(TABLES / "random_whole_station_metrics_by_station.csv", index=False)
    draw(station)
    (TABLES / "random_whole_station_design.json").write_text(json.dumps({"seed": SEED + 501, "repeats": args.repeats, "assignment": "five random non-overlapping whole-station groups; each station is held out exactly once", "interpretation": "random whole-station interpolation check. Do not substitute for the primary location-matched spatial-block validation."}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
