#!/usr/bin/env python3
"""Predict the full grid and evaluate only monitored-country European land."""
from __future__ import annotations

import argparse
import csv
import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from xgboost import XGBRegressor

from common import (StreamingMetrics, atomic_netcdf, feature_hash, load_feature_store,
                    read_splits, setup_logging, write_csv, write_json)
from config import (FEATURES, FIGURE_DIR, METRIC_DIR, MODEL_DIR, RANDOM_SEED,
                    SCATTER_SAMPLES, SITE_DIR, THRESHOLDS)
from map_real_sites import european_country_geometries, geometry_mask
from train_model import train_model


def stratified_plot_sample(y: np.ndarray, p: np.ndarray, count: int, rng) -> tuple[np.ndarray, np.ndarray]:
    if y.size <= count: return y, p
    edges = np.quantile(y, np.linspace(0, 1, 11)); selected = []; per_bin = max(1, count // 10)
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        candidates = np.flatnonzero((y >= lower) & ((y <= upper) if index == 9 else (y < upper)))
        if candidates.size: selected.append(rng.choice(candidates, min(per_bin, candidates.size), replace=False))
    indices = np.unique(np.concatenate(selected))[:count]; return y[indices], p[indices]


def spatial_attainment(mae: np.ndarray, valid_cells: np.ndarray, thresholds=THRESHOLDS) -> dict:
    valid_cells = np.asarray(valid_cells, bool) & np.isfinite(mae); denominator = int(valid_cells.sum())
    if not denominator: raise ValueError("No valid spatial assessment cells")
    result = {"denominator_cells": denominator}
    previous = None
    for threshold in sorted(thresholds):
        selected = valid_cells & (mae <= threshold); count = int(selected.sum())
        if previous is not None and np.any(previous & ~selected): raise RuntimeError("Threshold attainment is not nested")
        result[f"mae_le_{threshold:g}"] = {"cells": count, "fraction": count / denominator}; previous = selected
    return result


def country_masks(lat, lon, included_codes) -> tuple[np.ndarray, dict[int, str]]:
    geometries = european_country_geometries(); codes = sorted(included_codes)
    raster = np.zeros((lat.size, lon.size), dtype=np.int16); lookup = {}
    for number, code in enumerate(codes, 1):
        mask = geometry_mask(geometries[code], lat, lon); raster[mask & (raster == 0)] = number; lookup[number] = code
    return raster, lookup


def _base_map(title, lat, lon):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    projection = ccrs.PlateCarree(); fig, ax = plt.subplots(figsize=(12, 7.5), subplot_kw={"projection": projection})
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=.55,
                   edgecolor="0.15", zorder=4)
    ax.coastlines("110m", linewidth=.7, color="0.1", zorder=4)
    ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=projection)
    lines = ax.gridlines(draw_labels=True, linewidth=.25, alpha=.4); lines.top_labels = False; lines.right_labels = False
    ax.set_title(title); return fig, ax, projection


def plot_field(path_stem, title, lat, lon, field, cmap, label, vmin=None, vmax=None,
               norm=None, extend="neither"):
    fig, ax, projection = _base_map(title, lat, lon)
    image = ax.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, transform=projection)
    fig.colorbar(image, ax=ax, pad=.025, shrink=.88, label=label, extend=extend); fig.savefig(FIGURE_DIR / f"{path_stem}.png", dpi=300, bbox_inches="tight"); fig.savefig(FIGURE_DIR / f"{path_stem}.pdf", bbox_inches="tight"); plt.close(fig)


def plot_grid_temporal_mae(lat, lon, temporal_mae, assessment_land, valid_test_days):
    """Plot test-period mean absolute error at every valid assessment grid cell."""
    field = masked_temporal_mae(temporal_mae, assessment_land, valid_test_days)
    finite = field[np.isfinite(field)]
    if not finite.size:
        raise ValueError("No valid grid cells available for the temporal-MAE map")
    vmax = max(float(np.quantile(finite, .98)), 1e-6)
    plot_field("06_grid_temporal_mae", "Test-period grid-cell MAE", lat, lon,
               field, "YlOrRd", "Grid-cell MAE (µg m⁻³)", vmin=0.0,
               vmax=vmax, extend="max")


def masked_temporal_mae(temporal_mae, assessment_land, valid_test_days):
    """Mask grid-cell MAE to assessed land cells with at least one valid test day."""
    mae = np.asarray(temporal_mae, dtype=np.float64)
    land = np.asarray(assessment_land, dtype=bool)
    days = np.asarray(valid_test_days, dtype=np.int32)
    if not (mae.shape == land.shape == days.shape):
        raise ValueError("Temporal-MAE map inputs must have identical shapes")
    return np.where(land & (days > 0), mae, np.nan)


def plot_scatter(y, p, metrics):
    fig, ax = plt.subplots(figsize=(7.5, 7)); hb = ax.hexbin(y, p, gridsize=160, bins="log", mincnt=1, cmap="viridis")
    low, high = float(min(y.min(), p.min())), float(max(y.max(), p.max())); ax.plot([low, high], [low, high], "k--", label="1:1")
    slope, intercept = np.polyfit(y, p, 1); ax.plot([low, high], [slope*low+intercept, slope*high+intercept], color="crimson", label="Linear fit")
    text = "\n".join((f"R² = {metrics['R2']:.4f}", f"RMSE = {metrics['RMSE']:.3f}", f"r = {metrics['Pearson_r']:.4f}", f"MAE = {metrics['MAE']:.3f}", f"Bias = {metrics['bias']:.3f}", f"N = {metrics['N']:,}"))
    ax.text(.03, .97, text, transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=.9)); ax.set(xlabel="CAMS truth (µg m⁻³)", ylabel="Prediction (µg m⁻³)", xlim=(low, high), ylim=(low, high), title="Real-site-layout reconstruction: prediction vs CAMS truth")
    ax.legend(loc="lower right"); fig.colorbar(hb, ax=ax, label="log₁₀(sample count)"); fig.tight_layout(); fig.savefig(FIGURE_DIR / "05_prediction_vs_cams_truth.png", dpi=300); fig.savefig(FIGURE_DIR / "05_prediction_vs_cams_truth.pdf"); plt.close(fig)


def redraw_spatial_maps(mode: str = "full") -> None:
    """Redraw maps 02–04 and 06 from saved fields without rerunning inference."""
    path = METRIC_DIR / f"test_period_spatial_fields_{mode}.nc"
    if not path.is_file():
        raise FileNotFoundError(f"Spatial evaluation output not found: {path}")
    with xr.open_dataset(path) as source:
        lat, lon = np.asarray(source.lat), np.asarray(source.lon)
        assessment_land = np.asarray(source.assessment_land, dtype=bool)
        valid_test_days = np.asarray(source.valid_test_days, dtype=np.int32)
        truth = np.where(assessment_land, np.asarray(source.cams_truth_mean), np.nan)
        prediction = np.where(assessment_land, np.asarray(source.reconstructed_o3_mean), np.nan)
        error = np.where(assessment_land, np.asarray(source.signed_error_mean), np.nan)
        temporal_mae = np.asarray(source.temporal_mae, dtype=np.float64)
    common = np.r_[truth[np.isfinite(truth)], prediction[np.isfinite(prediction)]]
    vmin, vmax = np.quantile(common, [.02, .98])
    limit = max(float(np.quantile(np.abs(error[np.isfinite(error)]), .98)), 1e-6)
    plot_field("02_original_cams_o3", "Original CAMS surface O₃ (test-period mean)", lat, lon, truth, "turbo", "O₃ (µg m⁻³)", vmin=vmin, vmax=vmax)
    plot_field("03_reconstructed_o3", "Reconstructed surface O₃ (test-period mean)", lat, lon, prediction, "turbo", "O₃ (µg m⁻³)", vmin=vmin, vmax=vmax)
    plot_field("04_signed_error", "Signed error: prediction − CAMS truth", lat, lon, error, "RdBu_r", "Error (µg m⁻³)", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    plot_grid_temporal_mae(lat, lon, temporal_mae, assessment_land, valid_test_days)


def write_report(summary):
    overall = summary["overall_metrics"]; attainment = summary["spatial_attainment"]
    rows = ["# 基于真实站点布局的 CAMS 臭氧空间重建", "", "## 实验口径", "", "- 模拟站点仅使用真实站点空间位置；目标值来自映射 CAMS 网格，不使用真实监测浓度。", "- 多站落入同一 CAMS 网格时去重。", "- 仅在有有效监测站国家的陆地 test 格点评估。", "- 有符号误差定义为预测值减 CAMS 真值。", "", "## 整体重建精度", "", "| N | MAE | RMSE | Bias | R² | Pearson r |", "|---:|---:|---:|---:|---:|---:|", f"| {overall['N']:,} | {overall['MAE']:.4f} | {overall['RMSE']:.4f} | {overall['bias']:.4f} | {overall['R2']:.4f} | {overall['Pearson_r']:.4f} |", "", "## 空间达标比例", "", f"分母为 {attainment['denominator_cells']:,} 个至少含一个有效 test 日的评估陆地格点。", "", "| 阈值 | 达标格点 | 比例 |", "|---|---:|---:|"]
    for threshold in THRESHOLDS:
        value = attainment[f"mae_le_{threshold:g}"]; rows.append(f"| 逐格点 MAE ≤ {threshold:g} µg m⁻³ | {value['cells']:,} | {value['fraction']:.2%} |")
    rows += ["", "## 输出", "", "- 01：真实站点与 CAMS 网格映射图。", "- 02：test 期 CAMS 真值平均图。", "- 03：test 期模型重建平均图。", "- 04：test 期平均有符号误差图。", "- 05：预测值—CAMS 真值散点图。", "- 06：test 期逐格点时间 MAE 分布图。", "- `outputs/metrics/test_period_spatial_fields.nc`：完整空间数值。"]
    (METRIC_DIR / "RESULTS.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def evaluate(mode: str = "pilot", force: bool = False, max_days: int | None = None,
             n_estimators: int | None = None, device: str = "auto") -> dict:
    logger = setup_logging("evaluate"); summary_path = METRIC_DIR / f"evaluation_summary_{mode}.json"
    if summary_path.exists() and not force: return json.loads(summary_path.read_text(encoding="utf-8"))
    train_model(mode, device=device, n_estimators=n_estimators, days_per_split=max_days); model_path = MODEL_DIR / f"real_site_xgboost_{mode}.json"; metadata = json.loads((MODEL_DIR / f"model_metadata_{mode}.json").read_text())
    if metadata["feature_order"] != FEATURES or metadata["feature_order_sha256"] != feature_hash(FEATURES): raise ValueError("Model feature contract mismatch")
    model = XGBRegressor(); model.load_model(model_path); test_days = read_splits()["test"]
    if max_days is None and mode == "pilot": max_days = 2
    if max_days: test_days = test_days[:max_days]
    with xr.open_dataset(SITE_DIR / "site_mapping_and_domain.nc") as site_ds:
        lat, lon = np.asarray(site_ds.lat), np.asarray(site_ds.lon); assessment_land = np.asarray(site_ds.assessment_land, bool)
        included = str(site_ds.attrs["assessment_countries_adm0_a3"]).split(",")
    countries, country_lookup = country_masks(lat, lon, included); assessment_land &= countries > 0
    shape = assessment_land.shape; sums = {name: np.zeros(shape, np.float64) for name in ("truth", "prediction", "error", "absolute_error")}; counts = np.zeros(shape, np.int32)
    overall = StreamingMetrics(); by_country = {code: StreamingMetrics() for code in country_lookup.values()}; rng = np.random.default_rng(RANDOM_SEED + 901); scatter_y, scatter_p = [], []
    FeatureStore = load_feature_store(); per_day = max(1, int(np.ceil(SCATTER_SAMPLES / len(test_days))))
    with FeatureStore() as store:
        for number, day in enumerate(test_days, 1):
            X, y, valid = store.matrix(day); domain = valid & assessment_land.ravel(); prediction = np.full(y.shape, np.nan, np.float32); prediction[valid] = model.predict(X[valid]).astype(np.float32)
            yy, pp = y[domain], prediction[domain]; overall.update(yy, pp)
            country_flat = countries.ravel()
            for code_number, code in country_lookup.items():
                selected = domain & (country_flat == code_number)
                if selected.any(): by_country[code].update(y[selected], prediction[selected])
            sy, sp = stratified_plot_sample(yy, pp, per_day, rng); scatter_y.append(sy); scatter_p.append(sp)
            flat_indices = np.flatnonzero(domain); residual = pp - yy
            for name, values in (("truth", yy), ("prediction", pp), ("error", residual), ("absolute_error", np.abs(residual))): sums[name].ravel()[flat_indices] += values
            counts.ravel()[flat_indices] += 1
            logger.info("Inference %d/%d %s", number, len(test_days), day)
    means = {name: np.divide(values, counts, out=np.full(shape, np.nan), where=counts > 0).astype(np.float32) for name, values in sums.items()}; valid_cells = assessment_land & (counts > 0)
    attainment = spatial_attainment(means["absolute_error"], valid_cells); country_rows = []
    for code_number, code in country_lookup.items():
        cells = valid_cells & (countries == code_number)
        if not cells.any(): continue
        metrics = by_country[code].result(); spatial = spatial_attainment(means["absolute_error"], cells)
        row = {"country_a3": code, **metrics, "spatial_denominator_cells": spatial["denominator_cells"]}
        for threshold in THRESHOLDS: row[f"mae_le_{threshold:g}_fraction"] = spatial[f"mae_le_{threshold:g}"]["fraction"]
        country_rows.append(row)
    overall_result = overall.result(); summary = {"mode": mode, "test_days": len(test_days), "evaluation_domain": "land in geographic-European countries containing >=1 valid 2023-2024 O3 station", "overall_metrics": overall_result, "spatial_attainment": attainment, "countries": country_rows}
    out = xr.Dataset({"cams_truth_mean": (("lat", "lon"), means["truth"]), "reconstructed_o3_mean": (("lat", "lon"), means["prediction"]), "signed_error_mean": (("lat", "lon"), means["error"]), "temporal_mae": (("lat", "lon"), means["absolute_error"]), "valid_test_days": (("lat", "lon"), counts), "assessment_land": (("lat", "lon"), assessment_land.astype(np.uint8)), "country_code_id": (("lat", "lon"), countries)}, coords={"lat": lat, "lon": lon})
    out.temporal_mae.attrs.update(units="ug m-3", long_name="test-period grid-cell mean absolute error")
    for threshold in THRESHOLDS: out[f"mae_le_{threshold:g}"] = (("lat", "lon"), (valid_cells & (means["absolute_error"] <= threshold)).astype(np.uint8))
    out.attrs.update(error_definition="prediction - CAMS truth", country_code_lookup=json.dumps(country_lookup), test_days=len(test_days)); atomic_netcdf(out, METRIC_DIR / f"test_period_spatial_fields_{mode}.nc")
    write_json(summary_path, summary); write_csv(METRIC_DIR / f"country_metrics_{mode}.csv", country_rows)
    y_plot, p_plot = np.concatenate(scatter_y)[:SCATTER_SAMPLES], np.concatenate(scatter_p)[:SCATTER_SAMPLES]; np.savez_compressed(METRIC_DIR / f"scatter_sample_{mode}.npz", truth=y_plot, prediction=p_plot)
    masked_truth = np.where(assessment_land, means["truth"], np.nan); masked_prediction = np.where(assessment_land, means["prediction"], np.nan); masked_error = np.where(assessment_land, means["error"], np.nan)
    common = np.r_[masked_truth[np.isfinite(masked_truth)], masked_prediction[np.isfinite(masked_prediction)]]; vmin, vmax = np.quantile(common, [.02, .98]); limit = float(np.quantile(np.abs(masked_error[np.isfinite(masked_error)]), .98)); limit = max(limit, 1e-6)
    plot_field("02_original_cams_o3", "Original CAMS surface O₃ (test-period mean)", lat, lon, masked_truth, "turbo", "O₃ (µg m⁻³)", vmin=vmin, vmax=vmax)
    plot_field("03_reconstructed_o3", "Reconstructed surface O₃ (test-period mean)", lat, lon, masked_prediction, "turbo", "O₃ (µg m⁻³)", vmin=vmin, vmax=vmax)
    plot_field("04_signed_error", "Signed error: prediction − CAMS truth", lat, lon, masked_error, "RdBu_r", "Error (µg m⁻³)", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    plot_grid_temporal_mae(lat, lon, means["absolute_error"], assessment_land, counts)
    plot_scatter(y_plot, p_plot, overall_result); write_report(summary); return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode", choices=("pilot", "full"), default="pilot"); parser.add_argument("--max-days", type=int); parser.add_argument("--force", action="store_true"); parser.add_argument("--redraw-only", action="store_true", help="redraw maps 02-04 and 06 from saved NetCDF without inference"); args = parser.parse_args()
    if args.mode == "full" and args.max_days is not None: parser.error("full mode cannot limit test days")
    if args.redraw_only:
        redraw_spatial_maps(args.mode); return 0
    evaluate(args.mode, args.force, args.max_days); return 0


if __name__ == "__main__": raise SystemExit(main())
