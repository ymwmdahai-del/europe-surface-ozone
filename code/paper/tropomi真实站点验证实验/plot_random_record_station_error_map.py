#!/usr/bin/env python3
"""Map station-wise errors from the existing random station-date record test.

This uses the immutable 20% test records of the random-record model.  The same
station generally appears in train/validation records on other dates, therefore
this is an in-network missing-record interpolation map, *not* a whole-station
holdout or a spatial-extrapolation map.
"""
from __future__ import annotations

import csv
import json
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
TEST = TROPOMI / "cache/random_imputation/samples/full/test"
MODEL = TROPOMI / "outputs/models/tropomi_random_imputation_full.json"
SITE_FILE = CODE / "inflectionPoint/accuracyPoint/Europe/actual_monitor_sites_2023_2024.csv"
TABLES, FIGS = HERE / "outputs/tables", HERE / "outputs/figures"
EXTENT = [-24, 34, 31, 71.2]


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    residual = p - y
    return {"N": int(len(y)), "MAE": float(np.mean(np.abs(residual))), "Bias": float(np.mean(residual)),
            "RMSE": float(np.sqrt(np.mean(residual ** 2))), "R2": float(r2_score(y, p))}


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    X = np.load(TEST / "X.npy", mmap_mode="r")
    y = np.load(TEST / "y.npy")
    station_index = np.load(TEST / "station.npy")
    dates = np.load(TEST / "date.npy")
    model = XGBRegressor(); model.load_model(MODEL)
    prediction = model.predict(X).astype(np.float32)
    detail = pd.DataFrame({"date": dates, "station_index": station_index, "observed_o3": y, "predicted_o3": prediction})
    detail.to_csv(TABLES / "random_record_test_predictions.csv.gz", index=False, compression="gzip")
    station = detail.groupby("station_index", as_index=False).apply(
        lambda g: pd.Series({"test_record_count": len(g), "test_days": g.date.nunique(), "MAE": np.mean(np.abs(g.predicted_o3 - g.observed_o3)),
                           "Bias": np.mean(g.predicted_o3 - g.observed_o3), "RMSE": np.sqrt(np.mean((g.predicted_o3 - g.observed_o3) ** 2))}))
    site_rows = list(csv.DictReader(SITE_FILE.open(encoding="utf-8")))
    metadata = pd.DataFrame({"station_index": np.arange(len(site_rows)), "station_id": [r["station_id"] for r in site_rows],
                             "longitude": [float(r["longitude"]) for r in site_rows], "latitude": [float(r["latitude"]) for r in site_rows],
                             "country_a3": [r["natural_earth_country_a3"] for r in site_rows]})
    station = station.merge(metadata, on="station_index", validate="one_to_one")
    station.to_csv(TABLES / "random_record_test_metrics_by_station.csv", index=False)
    summary = {**metrics(y, prediction), "test_station_count": int(station.station_index.nunique()),
               "test_record_fraction": .20, "design": "Independent random station-date record split: 70% train, 10% validation, 20% test.",
               "critical_caveat": "A test station also occurs in training on other dates; results quantify within-network missing-record interpolation, not prediction at new stations or spatial extrapolation."}
    (TABLES / "random_record_test_station_map_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), subplot_kw={"projection": ccrs.PlateCarree()})
    for ax, key, cmap, title in zip(axes, ["MAE", "Bias"], ["magma_r", "coolwarm"], ["Random station-date test: station MAE", "Random station-date test: station Bias (prediction − observation)"]):
        limit = np.nanmax(np.abs(station.Bias)) if key == "Bias" else None
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#4a4a4a", linewidth=.55, zorder=2)
        ax.coastlines(resolution="50m", color="#4a4a4a", linewidth=.5, zorder=2)
        points = ax.scatter(station.longitude, station.latitude, c=station[key], s=18 + 3 * np.sqrt(station.test_record_count), cmap=cmap,
                            vmin=-limit if key == "Bias" else None, vmax=limit, edgecolor="k", linewidth=.15, transform=ccrs.PlateCarree(), zorder=3)
        ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
        ax.set(title=title, xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, linewidth=.45, color="#b0b0b0", alpha=.45)
        fig.colorbar(points, ax=ax, label=f"{key} (µg m⁻³)")
    fig.text(.5, .01, "Random 20% station-date test records. Test stations appear in training on other dates; this is within-network interpolation, not new-station validation.", ha="center", fontsize=8.3)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"08_random_record_station_mae_bias_map.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
