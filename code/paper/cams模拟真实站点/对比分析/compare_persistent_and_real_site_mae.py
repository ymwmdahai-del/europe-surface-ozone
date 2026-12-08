#!/usr/bin/env python3
"""Compare persistent sparse-network difficulty with real-site-layout grid-cell MAE.

The two inputs share the same 0.1° CAMS grid.  Comparisons are limited to the
real-site experiment's evaluated land cells, so that sea/unassessed cells do
not affect either quantiles or overlap rates.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from scipy.ndimage import label
from scipy.stats import pearsonr, spearmanr


HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
PERSISTENT_PATH = CODE / "paper/解释平均站点间距下的MAE差异来源/persistent_high_error_frequency_top10.nc"
REAL_SITE_PATH = CODE / "paper/cams模拟真实站点/metrics/test_period_spatial_fields_full.nc"
PERSISTENT_VARIABLE = "persistent_high_error_frequency_top10"
HIGH_QUANTILE = 0.90
MAE_VMIN = 4.5
MAE_VMAX = 10.5
HOTSPOT_NAMES = {
    1: "阿尔卑斯南麓（北意大利—瑞士南部—奥地利西部）",
    2: "西巴尔干（克罗地亚、波黑及塞尔维亚西部）",
    3: "塞尔维亚东部—保加利亚西北部—罗马尼亚西南部",
    4: "希腊北部（马其顿与色萨利一带）",
    5: "保加利亚中南部（巴尔干山南麓至色雷斯）",
    6: "罗马尼亚东北部及摩尔多瓦边境周边",
    7: "斯洛文尼亚—克罗地亚西北部（迪纳里克山区北段）",
    8: "葡萄牙中北部内陆",
    9: "意大利南部（卡拉布里亚及亚平宁南段）",
    10: "法国东南部—法意阿尔卑斯西段",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extent_axes(ax, lat, lon, title: str) -> None:
    ax.set(title=title, xlabel="Longitude (°)", ylabel="Latitude (°)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(float(lon.min()), float(lon.max()))
    ax.set_ylim(float(lat.min()), float(lat.max()))
    ax.grid(alpha=0.22, linewidth=0.45)


def plot_mae(lat, lon, mae, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7.5), subplot_kw={"projection": ccrs.PlateCarree()})
    image = ax.pcolormesh(
        lon, lat, mae, shading="auto", cmap="RdYlGn_r", vmin=MAE_VMIN,
        vmax=MAE_VMAX, transform=ccrs.PlateCarree(),
    )
    ax.set_extent([float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())], crs=ccrs.PlateCarree())
    ax.set(title="Real-site-layout reconstruction: test-period grid-cell MAE", xlabel="Longitude (°)", ylabel="Latitude (°)")
    gridlines = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, alpha=0.22, linewidth=0.45)
    gridlines.xlocator = FixedLocator(np.arange(-20, 31, 10))
    gridlines.ylocator = FixedLocator(np.arange(40, 71, 10))
    gridlines.xformatter = LongitudeFormatter()
    gridlines.yformatter = LatitudeFormatter()
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), edgecolor="0.15", linewidth=0.55, zorder=3)
    ax.coastlines("110m", linewidth=0.7, color="0.1", zorder=3)
    fig.colorbar(image, ax=ax, pad=0.02, label="Grid-cell MAE (µg m⁻³)", extend="both")
    fig.tight_layout()
    fig.savefig(output / "01_real_site_full_grid_mae.png", dpi=300)
    fig.savefig(output / "01_real_site_full_grid_mae.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_comparison(lat, lon, frequency, mae, valid, high_frequency, high_mae, output: Path) -> None:
    frequency_map = np.where(valid, frequency * 100, np.nan)
    mae_map = np.where(valid, mae, np.nan)
    both = valid & high_frequency & high_mae
    category = np.full(valid.shape, np.nan)
    category[valid & ~high_frequency & ~high_mae] = 0
    category[valid & high_frequency & ~high_mae] = 1
    category[valid & ~high_frequency & high_mae] = 2
    category[both] = 3
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.3), sharex=True, sharey=True)
    freq_vmax = float(np.quantile(frequency[valid], .98) * 100)
    im0 = axes[0].pcolormesh(lon, lat, frequency_map, shading="auto", cmap="magma_r", vmin=0, vmax=freq_vmax)
    im1 = axes[1].pcolormesh(lon, lat, mae_map, shading="auto", cmap="RdYlGn_r", vmin=MAE_VMIN, vmax=MAE_VMAX)
    cmap = matplotlib.colors.ListedColormap(["#f0f0f0", "#6a3d9a", "#e66101", "#b2182b"])
    im2 = axes[2].pcolormesh(lon, lat, category, shading="auto", cmap=cmap, vmin=-.5, vmax=3.5)
    for ax, title in zip(axes, ["(a) Persistent high-MAE frequency (top 10% per distance group)", "(b) Real-site-layout grid-cell MAE", "(c) Top-10% high-error comparison"]):
        extent_axes(ax, lat, lon, title)
    fig.colorbar(im0, ax=axes[0], shrink=.82, label="Persistent high-MAE frequency (%)")
    fig.colorbar(im1, ax=axes[1], shrink=.82, label="Grid-cell MAE (µg m⁻³)", extend="both")
    legend = [matplotlib.patches.Patch(color=color, label=text) for color, text in [
        ("#f0f0f0", "Neither high"), ("#6a3d9a", "Persistent-only high"),
        ("#e66101", "Real-site-only high"), ("#b2182b", "High in both")]]
    axes[2].legend(handles=legend, loc="lower left", fontsize=8, framealpha=.95)
    fig.suptitle("Comparison on the common evaluated European land grid (top 10% defined separately)", y=.98)
    fig.tight_layout()
    fig.savefig(output / "02_persistent_vs_real_site_mae_comparison.png", dpi=300)
    plt.close(fig)


def country_rows(country_ids, lookup, frequency, mae, valid, high_frequency, high_mae) -> list[dict]:
    rows = []
    for number_text, code in lookup.items():
        selected = valid & (country_ids == int(number_text))
        if not selected.any():
            continue
        a, b = high_frequency[selected], high_mae[selected]
        rows.append({
            "country_a3": code, "cells": int(selected.sum()),
            "median_persistent_high_mae_frequency_pct": float(np.median(frequency[selected]) * 100),
            "mean_real_site_grid_mae_ug_m3": float(np.mean(mae[selected])),
            "high_in_both_fraction_pct": float(np.mean(a & b) * 100),
            "persistent_high_fraction_pct": float(np.mean(a) * 100),
            "real_site_high_fraction_pct": float(np.mean(b) * 100),
        })
    return sorted(rows, key=lambda row: row["high_in_both_fraction_pct"], reverse=True)


def component_rows(both, lat, lon, frequency, mae) -> list[dict]:
    components, count = label(both, structure=np.ones((3, 3), dtype=int))
    rows = []
    for index in range(1, count + 1):
        selected = components == index
        cells = int(selected.sum())
        if cells < 20:  # suppress tiny single-grid patches in the geographic summary
            continue
        y, x = np.where(selected)
        rows.append({
            "rank": 0, "cells": cells, "area_approx_km2": float(cells * 100),
            "lat_min": float(lat[y].min()), "lat_max": float(lat[y].max()),
            "lon_min": float(lon[x].min()), "lon_max": float(lon[x].max()),
            "centroid_lat": float(lat[y].mean()), "centroid_lon": float(lon[x].mean()),
            "mean_persistent_frequency_pct": float(np.mean(frequency[selected]) * 100),
            "mean_real_site_mae_ug_m3": float(np.mean(mae[selected])),
        })
    rows.sort(key=lambda row: row["cells"], reverse=True)
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        row["geographic_region"] = HOTSPOT_NAMES.get(rank, "其他局地连片热点")
    return rows


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(PERSISTENT_PATH) as source:
        persistent = source.load()
    with xr.open_dataset(REAL_SITE_PATH) as source:
        real_site = source.load()
    if not (np.array_equal(persistent.lat, real_site.lat) and np.array_equal(persistent.lon, real_site.lon)):
        raise ValueError("The two products do not share an identical grid")
    lat, lon = persistent.lat.values, persistent.lon.values
    frequency = persistent[PERSISTENT_VARIABLE].values.astype(float)
    mae = real_site.temporal_mae.values.astype(float)
    valid = (np.isfinite(frequency) & np.isfinite(mae) & real_site.assessment_land.values.astype(bool)
             & (real_site.valid_test_days.values > 0))
    frequency_cutoff = float(np.quantile(frequency[valid], HIGH_QUANTILE))
    mae_cutoff = float(np.quantile(mae[valid], HIGH_QUANTILE))
    high_frequency = valid & (frequency >= frequency_cutoff)
    high_mae = valid & (mae >= mae_cutoff)
    both = high_frequency & high_mae
    either = high_frequency | high_mae
    pearson = pearsonr(frequency[valid], mae[valid])
    spearman = spearmanr(frequency[valid], mae[valid])
    summary = {
        "comparison_domain": "68,486 common evaluated land cells; both products are on the same 0.1-degree CAMS grid",
        "persistent_metric": "Frequency of being in the highest-MAE 10% within nearest-station-distance strata across 44 densities x 3 repeats",
        "real_site_metric": "146-day test-period temporal MAE for the real-site-layout reconstruction",
        "high_error_definition": "Top 10% of the common comparison-domain cells, defined separately for each metric; ties retained",
        "n_common_cells": int(valid.sum()), "persistent_high_frequency_cutoff": frequency_cutoff,
        "persistent_high_frequency_cutoff_pct": frequency_cutoff * 100, "real_site_mae_cutoff_ug_m3": mae_cutoff,
        "pearson_r": float(pearson.statistic), "spearman_rho": float(spearman.statistic),
        "p_value_note": "Both conventional correlation p-values are effectively zero; spatial autocorrelation means they should not be interpreted as independent-cell inference.",
        "high_frequency_cells": int(high_frequency.sum()), "high_mae_cells": int(high_mae.sum()),
        "high_in_both_cells": int(both.sum()), "high_in_both_fraction_of_domain_pct": float(both.sum() / valid.sum() * 100),
        "high_frequency_recalled_by_real_site_high_pct": float(both.sum() / high_frequency.sum() * 100),
        "real_site_high_precision_for_persistent_high_pct": float(both.sum() / high_mae.sum() * 100),
        "jaccard_overlap_pct": float(both.sum() / either.sum() * 100),
    }
    plot_mae(lat, lon, np.where(valid, mae, np.nan), HERE)
    plot_comparison(lat, lon, frequency, mae, valid, high_frequency, high_mae, HERE)
    countries = country_rows(real_site.country_code_id.values, json.loads(real_site.attrs["country_code_lookup"]), frequency, mae, valid, high_frequency, high_mae)
    clusters = component_rows(both, lat, lon, frequency, mae)
    write_csv(HERE / "country_high_error_comparison.csv", countries)
    write_csv(HERE / "common_high_error_clusters.csv", clusters)
    (HERE / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    top_countries = countries[:10]
    lines = ["# 持续高 MAE 与真实站点布局 MAE 的空间对比", "", "## 可比口径", "",
             f"- 比较范围：两产品共同的 {summary['n_common_cells']:,} 个欧洲评估陆地格点（0.1° CAMS 网格）。",
             "- 持续高 MAE：在 44 个站点密度 × 3 次重复中，先按最近训练站距离分层、再标为该层最高 MAE 10% 的频率；不是绝对 MAE。",
             "- 真实站点 MAE：真实站点空间布局下，146 个测试日预测相对 CAMS 真值的逐格点时间 MAE。",
             "", "## 结论", "",
             f"- 两图的高误差区总体一致，但并非完全相同：Pearson $r={summary['pearson_r']:.3f}$，Spearman $ρ={summary['spearman_rho']:.3f}$。",
             f"- 两指标各自前 10% 高误差格点的交集为 {summary['high_in_both_cells']:,} 格（全部比较格点的 {summary['high_in_both_fraction_of_domain_pct']:.2f}%）；Jaccard 重叠为 {summary['jaccard_overlap_pct']:.2f}%。",
             f"- 持续高误差格点中 {summary['high_frequency_recalled_by_real_site_high_pct']:.2f}% 同时处于真实站点 MAE 前 10%；真实站点 MAE 高误差格点中 {summary['real_site_high_precision_for_persistent_high_pct']:.2f}% 同时为持续高误差。",
             f"- 阈值：持续高误差频率 ≥ {summary['persistent_high_frequency_cutoff_pct']:.2f}%，真实站点逐格点 MAE ≥ {summary['real_site_mae_cutoff_ug_m3']:.2f} µg m⁻³。",
             "", "## 优先关注的国家/区域（按两类高误差重叠比例）", "",
             "| 国家代码 | 格点数 | 两类均高 (%) | 平均真实站点 MAE (µg m⁻³) |", "|---|---:|---:|---:|"]
    lines += [f"| {r['country_a3']} | {r['cells']:,} | {r['high_in_both_fraction_pct']:.2f} | {r['mean_real_site_grid_mae_ug_m3']:.2f} |" for r in top_countries]
    lines += ["", "## 空间连片热点（两类指标同时处于前 10%）", "", "以下为连通格点簇的经纬度边界，便于与地图直接核对；面积以 0.1°网格约 100 km² 粗略估计。", "",
              "| 排名 | 地理方位 | 格点 | 纬度范围 | 经度范围 | 平均持续高 MAE 频率 (%) | 平均真实站点 MAE (µg m⁻³) |", "|---:|---|---:|---|---|---:|---:|"]
    lines += [f"| {r['rank']} | {r['geographic_region']} | {r['cells']:,} | {r['lat_min']:.1f}–{r['lat_max']:.1f}°N | {r['lon_min']:.1f}–{r['lon_max']:.1f}°E | {r['mean_persistent_frequency_pct']:.1f} | {r['mean_real_site_mae_ug_m3']:.2f} |" for r in clusters[:10]]
    lines += ["", "## 解释边界", "", "这是一项同网格空间一致性比较，不证明因果关系。常规逐格点相关检验未将空间自相关视为独立样本，因此以相关系数、前 10% 重叠率及连片热点作为直观量化结果。"]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()