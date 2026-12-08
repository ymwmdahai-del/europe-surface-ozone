#!/usr/bin/env python3
"""Full-grid inference, streaming metrics, annual means and requested PDF plots."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from xgboost import XGBRegressor

from config import (
    FEATURES, FIGURE_DIR, METRIC_DIR, MODEL_DIR, RANDOM_SEED, SCATTER_SAMPLES,
    SPLIT_DIR, all_dates, ensure_directories,
)
from data_access import FeatureStore
from utils import atomic_netcdf, setup_logging, write_json


class StreamingMetrics:
    def __init__(self):
        self.n = 0
        self.sum_y = self.sum_p = self.sum_y2 = self.sum_p2 = self.sum_yp = 0.0
        self.sse = self.sae = self.bias_sum = 0.0

    def update(self, y, p):
        y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
        self.n += y.size
        self.sum_y += y.sum(); self.sum_p += p.sum()
        self.sum_y2 += np.dot(y, y); self.sum_p2 += np.dot(p, p); self.sum_yp += np.dot(y, p)
        residual = p - y
        self.sse += np.dot(residual, residual); self.sae += np.abs(residual).sum(); self.bias_sum += residual.sum()

    def result(self):
        if self.n == 0:
            raise ValueError("No valid test predictions")
        sst = self.sum_y2 - self.sum_y ** 2 / self.n
        covariance = self.sum_yp - self.sum_y * self.sum_p / self.n
        variance_y = self.sum_y2 - self.sum_y ** 2 / self.n
        variance_p = self.sum_p2 - self.sum_p ** 2 / self.n
        return {
            "N": self.n, "R2": 1.0 - self.sse / sst,
            "RMSE": float(np.sqrt(self.sse / self.n)),
            "Pearson_r": float(covariance / np.sqrt(variance_y * variance_p)),
            "MAE": self.sae / self.n, "bias": self.bias_sum / self.n,
        }


def read_test_dates() -> set[date]:
    result = set()
    with (SPLIT_DIR / "date_splits.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                result.add(date.fromisoformat(row["date"]))
    return result


def stratified_plot_sample(y: np.ndarray, p: np.ndarray, count: int, rng) -> tuple[np.ndarray, np.ndarray]:
    if y.size <= count:
        return y, p
    edges = np.quantile(y, np.linspace(0, 1, 11))
    selected = []
    per_bin = max(1, count // 10)
    for lower, upper in zip(edges[:-1], edges[1:]):
        candidates = np.where((y >= lower) & (y <= upper))[0]
        if candidates.size:
            selected.append(rng.choice(candidates, min(per_bin, candidates.size), replace=False))
    indices = np.unique(np.concatenate(selected))[:count]
    return y[indices], p[indices]


def plot_scatter(y, p, metrics):
    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    hb = ax.hexbin(y, p, gridsize=180, bins="log", mincnt=1, cmap="viridis")
    low, high = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    ax.plot([low, high], [low, high], "k--", lw=1.5, label="1:1")
    slope, intercept = np.polyfit(y, p, 1)
    ax.plot([low, high], [slope * low + intercept, slope * high + intercept], color="crimson", lw=1.5, label="Linear fit")
    text = "\n".join([f"R² = {metrics['R2']:.4f}", f"RMSE = {metrics['RMSE']:.3f}", f"r = {metrics['Pearson_r']:.4f}", f"MAE = {metrics['MAE']:.3f}", f"Bias = {metrics['bias']:.3f}", f"N = {metrics['N']:,}"])
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7"))
    ax.set(xlabel="True CAMS O₃ at 0 m (µg m⁻³)", ylabel="Predicted O₃ (µg m⁻³)", title="XGBoost surface O₃: predictions vs truth", xlim=(low, high), ylim=(low, high))
    ax.legend(loc="lower right"); fig.colorbar(hb, ax=ax, label="log₁₀(sample count)")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "prediction_vs_truth_scatter.pdf"); plt.close(fig)


def plot_residuals(residual):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.hist(residual, bins=150, density=True, color="#377eb8", alpha=0.8)
    ax.axvline(0, color="black", ls="--", lw=1.3)
    ax.axvline(np.mean(residual), color="crimson", lw=1.3, label="Mean")
    q = np.quantile(residual, [0.025, 0.5, 0.975])
    text = f"Mean = {np.mean(residual):.3f}\nMedian = {q[1]:.3f}\nSD = {np.std(residual):.3f}\n2.5–97.5% = [{q[0]:.3f}, {q[2]:.3f}]"
    ax.text(0.98, 0.96, text, transform=ax.transAxes, va="top", ha="right", bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7"))
    ax.set(xlabel="Residual: predicted − true (µg m⁻³)", ylabel="Probability density", title="Test residual distribution (stratified plotting sample)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURE_DIR / "residual_distribution.pdf"); plt.close(fig)


def plot_map(year, lat, lon, prediction, truth, residual):
    try:
        import cartopy.crs as ccrs
        projection = ccrs.PlateCarree()
        fig, axes = plt.subplots(1, 3, figsize=(16, 6), subplot_kw={"projection": projection})
        transform = projection
    except Exception:
        fig, axes = plt.subplots(1, 3, figsize=(16, 6)); transform = None
    common = np.concatenate([prediction[np.isfinite(prediction)], truth[np.isfinite(truth)]])
    # Derive the shared prediction/truth scale from each year's actual annual
    # fields. Robust limits retain spatial contrast without letting a few
    # extreme cells dominate the color scale.
    vmin, vmax = (float(value) for value in np.quantile(common, [0.02, 0.98]))
    limit = np.nanquantile(np.abs(residual), 0.98)
    images = []
    for ax, field, title in zip(axes, (prediction, truth, residual), ("Predicted", "True CAMS 0 m", "Residual (predicted − true)")):
        kwargs = {"shading": "auto"}
        if transform is not None:
            kwargs["transform"] = transform
        if field is residual:
            image = ax.pcolormesh(lon, lat, field, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), **kwargs)
        else:
            image = ax.pcolormesh(lon, lat, field, cmap="turbo", vmin=vmin, vmax=vmax, **kwargs)
        images.append(image); ax.set_title(title)
        if transform is not None:
            try:
                ax.coastlines(resolution="110m", linewidth=0.7); ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=transform)
                gridlines = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
                # Each of the three adjacent panels keeps only top longitude
                # and left latitude labels so labels never overlap neighbors.
                gridlines.top_labels = True
                gridlines.bottom_labels = False
                gridlines.left_labels = True
                gridlines.right_labels = False
            except Exception:
                pass
        else:
            ax.set(xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(images[0], ax=axes[:2], orientation="horizontal", fraction=0.06, pad=0.09, label="O₃ (µg m⁻³)")
    fig.colorbar(images[2], ax=axes[2], orientation="horizontal", fraction=0.06, pad=0.09, label="Residual (µg m⁻³)")
    fig.suptitle(f"European annual-mean surface O₃ — {year}", fontsize=15)
    fig.savefig(FIGURE_DIR / f"europe_surface_o3_annual_mean_{year}.pdf", bbox_inches="tight"); plt.close(fig)


def plot_importance(model):
    importance = model.feature_importances_
    order = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(np.asarray(FEATURES)[order], importance[order], color="#4daf4a")
    ax.set(xlabel="Gain-based importance", title="XGBoost feature importance")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "feature_importance.pdf"); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scatter-samples", type=int, default=SCATTER_SAMPLES)
    parser.add_argument("--max-days", type=int, help="Smoke-test limit")
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("evaluate", MODEL_DIR.parent / "logs")
    model = XGBRegressor()
    model.load_model(MODEL_DIR / "surface_o3_xgboost.json")
    with (MODEL_DIR / "model_metadata.json").open(encoding="utf-8") as stream:
        model_metadata = json.load(stream)
    feature_hash = hashlib.sha256("\n".join(FEATURES).encode()).hexdigest()
    if model_metadata.get("feature_order_sha256") != feature_hash or model_metadata.get("feature_order") != FEATURES:
        raise ValueError("Configured feature order differs from the trained model metadata")
    test_dates = read_test_dates()
    metrics = StreamingMetrics(); rng = np.random.default_rng(RANDOM_SEED + 99)
    test_total_pixels = 0
    test_target_valid_pixels = 0
    scatter_y, scatter_p = [], []
    annual = {year: {name: None for name in ("prediction_sum", "prediction_count", "truth_sum", "truth_count")} for year in (2023, 2024)}
    days = list(all_dates())[2:]
    if args.max_days:
        days = days[:args.max_days]
    per_day_plot = max(1, int(np.ceil(args.scatter_samples / max(1, len(test_dates)))))
    with FeatureStore() as store:
        rows, cols = store.lat.size, store.lon.size
        for index, day in enumerate(days, 1):
            X, y, valid = store.matrix(day)
            prediction = np.full(y.shape, np.nan, dtype=np.float32)
            prediction[valid] = model.predict(X[valid]).astype(np.float32)
            if day in test_dates:
                test_total_pixels += y.size
                test_target_valid_pixels += int(np.isfinite(y).sum())
                metrics.update(y[valid], prediction[valid])
                sy, sp = stratified_plot_sample(y[valid], prediction[valid], per_day_plot, rng)
                scatter_y.append(sy); scatter_p.append(sp)
            target = y.reshape(rows, cols); pred = prediction.reshape(rows, cols)
            target = np.where(np.isfinite(pred), target, np.nan)
            state = annual[day.year]
            for prefix, field in (("prediction", pred), ("truth", target)):
                finite = np.isfinite(field)
                if state[f"{prefix}_sum"] is None:
                    state[f"{prefix}_sum"] = np.zeros(field.shape, dtype=np.float64)
                    state[f"{prefix}_count"] = np.zeros(field.shape, dtype=np.int32)
                state[f"{prefix}_sum"][finite] += field[finite]
                state[f"{prefix}_count"][finite] += 1
            if index % 10 == 0:
                logger.info("Inference %d/%d", index, len(days))
        lat, lon = store.lat.copy(), store.lon.copy()
    result = metrics.result()
    result["total_test_pixels"] = test_total_pixels
    result["target_valid_pixels"] = test_target_valid_pixels
    result["valid_fraction_of_grid"] = result["N"] / test_total_pixels
    result["valid_fraction_of_target"] = result["N"] / test_target_valid_pixels
    write_json(METRIC_DIR / "test_metrics.json", result)
    with (METRIC_DIR / "test_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream); writer.writerow(result.keys()); writer.writerow(result.values())
    y_plot = np.concatenate(scatter_y)[:args.scatter_samples]
    p_plot = np.concatenate(scatter_p)[:args.scatter_samples]
    np.savez_compressed(METRIC_DIR / "scatter_sample.npz", truth=y_plot, prediction=p_plot)
    plot_scatter(y_plot, p_plot, result); plot_residuals(p_plot - y_plot); plot_importance(model)
    for year, state in annual.items():
        if state["prediction_sum"] is None:
            continue
        prediction = np.divide(state["prediction_sum"], state["prediction_count"], out=np.full_like(state["prediction_sum"], np.nan), where=state["prediction_count"] > 0).astype(np.float32)
        truth = np.divide(state["truth_sum"], state["truth_count"], out=np.full_like(state["truth_sum"], np.nan), where=state["truth_count"] > 0).astype(np.float32)
        residual = prediction - truth
        ds = xr.Dataset({"predicted_o3": (("lat", "lon"), prediction), "true_o3": (("lat", "lon"), truth), "residual": (("lat", "lon"), residual)}, coords={"lat": lat, "lon": lon})
        ds.attrs.update(title=f"Annual mean European surface O3 for {year}", residual_definition="predicted_o3 - true_o3")
        for name in ds.data_vars:
            ds[name].attrs.update(units="ug m-3")
        atomic_netcdf(ds, METRIC_DIR / f"annual_mean_surface_o3_{year}.nc")
        plot_map(year, lat, lon, prediction, truth, residual)
    logger.info("Evaluation complete: %s", json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
