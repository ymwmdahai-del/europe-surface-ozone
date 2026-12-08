#!/usr/bin/env python3
"""Reproducible TROPOMI + real-monitor spatial validation experiment.

The script intentionally keeps (1) spatial held-station validation, (2) the
legacy random station-day split, and (3) CAMS simulation results separate.
It must be run after ``prepare_spatial_folds.py`` and is suitable for the
detached launcher in this directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
TROPOMI = CODE / "troopomiTrain"
sys.path.insert(0, str(TROPOMI))
from build_samples import StationFeatureStore  # noqa: E402
from common import read_date_splits  # noqa: E402
from config import END_DATE, FEATURES, RANDOM_SEED, START_DATE, XGBOOST_PARAMS  # noqa: E402

OUT = HERE / "outputs"
TABLES, FIGS, CACHE = OUT / "tables", OUT / "figures", OUT / "cache"
FOLD_FILE = TABLES / "spatial_fold_assignment.csv"
PERSISTENT = CODE / "paper/解释平均站点间距下的MAE差异来源/persistent_high_error_frequency_top10.nc"
SEED = 20260923
N_BOOT = 500
DIST_BINS = np.array([0, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2500])
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURES)}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {"N": len(y), "MAE": float(np.mean(abs(e))), "Bias": float(np.mean(e)), "RMSE": float(np.sqrt(np.mean(e ** 2))), "R2": float(r2_score(y, p))}


def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    return np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]


def nearest_km(lat: np.ndarray, lon: np.ndarray, train_lat: np.ndarray, train_lon: np.ndarray) -> np.ndarray:
    chord = cKDTree(xyz(train_lat, train_lon)).query(xyz(lat, lon), workers=-1)[0]
    return 2 * 6371.0088 * np.arcsin(np.clip(chord / 2, 0, 1))


def cache_all_station_samples(force: bool = False) -> dict[str, np.ndarray]:
    """Build a reusable all-station / all-date feature cache without target leakage."""
    path = CACHE / "all_station_samples.npz"
    if path.exists() and not force:
        return dict(np.load(path, allow_pickle=False))
    CACHE.mkdir(parents=True, exist_ok=True)
    dates = [START_DATE + timedelta(days=i) for i in range((END_DATE - START_DATE).days + 1)]
    xx, yy, ss, dd = [], [], [], []
    with StationFeatureStore() as store:
        probe = next(iter((TROPOMI / "cache/tropomi_station_daily").glob("TROPOMI_tc_o3_*.npz")))
        with np.load(probe) as values:
            cached_station_count = int(values["value"].size)
        # Keep store arrays aligned to the historic collocation cache; the
        # monitor inventory acquired appended rows after this cache was built.
        for name in ("site_rows", "codes", "monitor_index", "rows", "cols"):
            setattr(store, name, getattr(store, name)[:cached_station_count])
        for number, day in enumerate(dates, 1):
            X, y, valid = store.matrix(day)
            pos = np.flatnonzero(valid)
            if pos.size:
                xx.append(X[pos]); yy.append(y[pos]); ss.append(pos.astype(np.int32)); dd.append(np.full(pos.size, np.datetime64(day), dtype="datetime64[D]"))
            if number % 30 == 0:
                print(f"cached features through {day.isoformat()} ({number}/{len(dates)} days)", flush=True)
    result = {"X": np.concatenate(xx), "y": np.concatenate(yy), "station": np.concatenate(ss), "date": np.concatenate(dd)}
    np.savez_compressed(path, **result)
    return result


def train_predict(Xtr, ytr, Xva, yva, Xte, seed: int, estimators: int) -> np.ndarray:
    params = dict(XGBOOST_PARAMS)
    params.update(n_estimators=estimators, random_state=seed, n_jobs=56, tree_method="hist")
    model = XGBRegressor(**params, early_stopping_rounds=80)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model.predict(Xte).astype(np.float32)


def station_bootstrap(frame: pd.DataFrame, value: str = "MAE") -> tuple[float, float]:
    rng = np.random.default_rng(SEED + 71)
    stations = frame.station_index.unique()
    per = {s: frame.loc[frame.station_index == s] for s in stations}
    values = []
    for _ in range(N_BOOT):
        picked = rng.choice(stations, len(stations), replace=True)
        sample = pd.concat([per[s] for s in picked], ignore_index=True)
        values.append(metrics(sample.observed_o3.values, sample.predicted_o3.values)[value])
    return tuple(np.quantile(values, [.025, .975]))


def run_spatial_cv(data: dict[str, np.ndarray], folds: pd.DataFrame, estimators: int) -> pd.DataFrame:
    target = TABLES / "spatial_cv_predictions.csv.gz"
    if target.exists():
        return pd.read_csv(target)
    X, y, station, dates = data["X"], data["y"], data["station"], data["date"]
    split_dates = read_date_splits()
    valid_dates = np.asarray(split_dates["valid"], dtype="datetime64[D]")
    rows = []
    fold_by_station = folds.set_index("station_index").fold.to_dict()
    station_folds = np.array([fold_by_station[int(s)] for s in station])
    for fold in sorted(folds.fold.unique()):
        test = station_folds == fold
        train = ~test
        validation = train & np.isin(dates, valid_dates)
        fitting = train & ~np.isin(dates, valid_dates)
        prediction = train_predict(X[fitting], y[fitting], X[validation], y[validation], X[test], SEED + int(fold), estimators)
        part = pd.DataFrame({"date": dates[test], "station_index": station[test], "fold": fold, "observed_o3": y[test], "predicted_o3": prediction})
        rows.append(part)
        print(f"finished spatial fold {fold}: {test.sum():,} held-out records", flush=True)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(target, index=False, compression="gzip")
    return result


def add_station_metadata(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keep = folds[["station_index", "station_id", "latitude", "longitude", "country_a3", "fold", "nearest_training_station_km"]]
    return pred.merge(keep, on=["station_index", "fold"], validate="many_to_one")


def plot_spatial_results(pred: pd.DataFrame) -> pd.DataFrame:
    overall = metrics(pred.observed_o3.values, pred.predicted_o3.values)
    low, high = station_bootstrap(pred)
    summary = pd.DataFrame([{**overall, "MAE_ci95_low": low, "MAE_ci95_high": high, "test_station_count": pred.station_index.nunique(),
                             "validation": "five-fold spatial blocked whole-station holdout; prediction model never sees the station"}])
    summary.to_csv(TABLES / "spatial_cv_metrics.csv", index=False)
    station = pred.groupby(["station_index", "station_id", "latitude", "longitude", "country_a3", "nearest_training_station_km"], as_index=False).apply(
        lambda g: pd.Series({"valid_test_days": g.date.nunique(), "N": len(g), "MAE": abs(g.predicted_o3 - g.observed_o3).mean(), "Bias": (g.predicted_o3 - g.observed_o3).mean(), "RMSE": np.sqrt(np.mean((g.predicted_o3 - g.observed_o3) ** 2))})).reset_index(drop=True)
    station.to_csv(TABLES / "station_whole_holdout_metrics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), subplot_kw={"projection": ccrs.PlateCarree()})
    for ax, key, cmap, title in zip(axes, ["MAE", "Bias"], ["magma_r", "coolwarm"], ["Held-station MAE", "Held-station bias (prediction − observation)"]):
        lim = np.nanmax(abs(station.Bias)) if key == "Bias" else None
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#4a4a4a", linewidth=.55, zorder=2)
        ax.coastlines(resolution="50m", color="#4a4a4a", linewidth=.5, zorder=2)
        sc = ax.scatter(station.longitude, station.latitude, c=station[key], s=18 + 1.5 * np.sqrt(station.valid_test_days), cmap=cmap, vmin=-lim if key == "Bias" else None, vmax=lim, edgecolor="k", linewidth=.15, transform=ccrs.PlateCarree(), zorder=3)
        ax.set(title=title, xlabel="Longitude (°)", ylabel="Latitude (°)"); ax.grid(alpha=.2); fig.colorbar(sc, ax=ax, label=f"{key} (µg m⁻³)")
    save(fig, "02_real_station_mae_bias_map")
    return station


def distance_analysis(pred: pd.DataFrame, station: pd.DataFrame) -> None:
    pred = pred.copy(); pred["distance_bin"] = pd.cut(pred.nearest_training_station_km, DIST_BINS, right=False)
    rows = []
    for label, g in pred.groupby("distance_bin", observed=True):
        if g.station_index.nunique() >= 10:
            lo, hi = station_bootstrap(g)
            rows.append({"distance_bin": str(label), "distance_mid_km": g.nearest_training_station_km.median(), "station_count": g.station_index.nunique(), **metrics(g.observed_o3.values, g.predicted_o3.values), "MAE_ci95_low": lo, "MAE_ci95_high": hi})
    table = pd.DataFrame(rows); table.to_csv(TABLES / "distance_error_by_station_bin.csv", index=False)
    # Smooth station-level MAE only over intervals with >= 10 supporting stations.
    order = station.sort_values("nearest_training_station_km"); x, y = order.nearest_training_station_km.values, order.MAE.values
    smooth = gaussian_filter1d(y, sigma=max(2, len(y) // 35), mode="nearest"); slope = np.gradient(smooth, x)
    support = np.array([np.sum(abs(x - value) <= 30) for value in x])
    platform = (support >= 10) & (abs(slope) <= 0.005)
    pd.DataFrame({"distance_km": x, "station_mae": y, "smoothed_mae": smooth, "local_slope_ug_m3_per_km": slope, "local_station_support": support, "platform_criterion_met": platform}).to_csv(TABLES / "distance_mae_smooth_and_slope.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title in zip(axes, ["MAE", "Bias"], ["Distance–MAE", "Distance–Bias"]):
        ax.scatter(station.nearest_training_station_km, station[key], s=16, alpha=.5, color="#555555")
        if key == "MAE": ax.plot(x, smooth, color="#d95f02", lw=2.3, label="smoothed station MAE")
        ax.set(xlabel="Held station → nearest training station (km)", ylabel=f"{key} (µg m⁻³)", title=title); ax.grid(alpha=.25); ax.legend() if key == "MAE" else None
    save(fig, "03_distance_mae_bias")
    decision = {"predeclared_platform_rule": "A data-supported platform requires ≥10 stations within ±30 km and |local smoothed MAE slope| ≤0.005 µg m−3 km−1; it is reported only as a descriptive local interval, not forced.",
                "supported_station_distance_range_km": [float(x.min()), float(x.max())], "platform_supported_station_count": int(platform.sum()),
                "interpretation": "Nearest-station distance is an extrapolation distance, and is not the 44-level simulated-network mean inter-station spacing."}
    (TABLES / "distance_platform_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n")


def density_experiment(data: dict[str, np.ndarray], pred: pd.DataFrame, folds: pd.DataFrame, estimators: int) -> None:
    out = TABLES / "real_station_density_results.csv"
    if out.exists(): return
    # Fixed held stations and fixed baseline test dates; all density models use identical test rows.
    dates = data["date"]; test_dates = np.asarray(read_date_splits()["test"], dtype="datetime64[D]")
    X, y, s = data["X"], data["y"], data["station"]
    fold_by_station = folds.set_index("station_index").fold.to_dict(); sf = np.array([fold_by_station[int(v)] for v in s])
    all_rows = []
    for fold in sorted(folds.fold.unique()):
        hold = sf == fold
        test = hold & np.isin(dates, test_dates)
        candidates = np.unique(s[~hold]); rng = np.random.default_rng(SEED + 100 * fold)
        # Nested 7-level real-station networks; counts are fractions of eligible training stations.
        counts = np.unique(np.clip(np.rint(len(candidates) * np.array([.08, .15, .25, .40, .55, .75, 1.0])).astype(int), 20, len(candidates)))
        for repeat in range(3):
            sequence = rng.permutation(candidates)
            for level, count in enumerate(counts, 1):
                chosen = sequence[:count]; fitting = np.isin(s, chosen) & ~np.isin(dates, test_dates); validation = np.isin(s, chosen) & np.isin(dates, test_dates)
                p = train_predict(X[fitting], y[fitting], X[validation], y[validation], X[test], SEED + 1000 * fold + 50 * repeat + level, estimators)
                sites = folds.set_index("station_index").loc[chosen]
                spacing = nearest_km(sites.latitude.values, sites.longitude.values, sites.latitude.values, sites.longitude.values)
                # exclude identity neighbor by querying k=2
                tree = cKDTree(xyz(sites.latitude.values, sites.longitude.values)); ch = tree.query(xyz(sites.latitude.values, sites.longitude.values), k=2)[0][:, 1]
                mean_spacing = float(np.mean(2 * 6371.0088 * np.arcsin(np.clip(ch / 2, 0, 1))))
                all_rows.append({"fold": fold, "repeat": repeat + 1, "density_level": level, "training_station_count": count, "mean_training_station_nn_km": mean_spacing, **metrics(y[test], p)})
                print(f"density fold={fold} repeat={repeat + 1} level={level}/{len(counts)}", flush=True)
    result = pd.DataFrame(all_rows); result.to_csv(out, index=False)
    agg = result.groupby(["density_level", "training_station_count", "mean_training_station_nn_km"], as_index=False).agg(MAE=("MAE", "mean"), MAE_low=("MAE", "min"), MAE_high=("MAE", "max"))
    agg.to_csv(TABLES / "real_station_density_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 5.1)); ax.plot(agg.mean_training_station_nn_km, agg.MAE, "o-", color="#1b9e77"); ax.fill_between(agg.mean_training_station_nn_km, agg.MAE_low, agg.MAE_high, color="#1b9e77", alpha=.22)
    ax.invert_xaxis(); ax.set(xlabel="Mean nearest-neighbour spacing among training stations (km; lower = denser)", ylabel="Held-station MAE (µg m⁻³)", title="Real-station density experiment: three nested repeats"); ax.grid(alpha=.25); save(fig, "04_density_spacing_vs_real_test_mae")


def persistent_and_factors(pred: pd.DataFrame, station: pd.DataFrame, data: dict[str, np.ndarray]) -> None:
    if not PERSISTENT.exists():
        return
    with xr.open_dataset(PERSISTENT) as ds:
        field = ds["persistent_high_error_frequency_top10"].load()
    station = station.copy(); station["persistent_frequency"] = field.sel(lat=xr.DataArray(station.latitude.values, dims="s"), lon=xr.DataArray(station.longitude.values, dims="s"), method="nearest").values
    # Feature covariates are station/test-observation means, never interpolated station errors.
    lookup = station.set_index("station_index").index
    rec = pd.DataFrame({"station_index": data["station"], "no2": data["X"][:, FEATURE_INDEX["TROPOMI_tcno2"]], "population": data["X"][:, FEATURE_INDEX["Population"]]})
    cov = rec.groupby("station_index", as_index=False).mean(); station = station.merge(cov, on="station_index", how="left")
    station["distance_group"] = pd.qcut(station.nearest_training_station_km, q=min(5, station.shape[0] // 20), duplicates="drop")
    station["region"] = station.country_a3
    cutoff = station.persistent_frequency.quantile(.75)
    station["simulated_difficult"] = station.persistent_frequency >= cutoff
    rows = []
    for _, group in station.groupby(["distance_group", "region"], observed=True):
        if group.simulated_difficult.nunique() == 2:
            hi, lo = group[group.simulated_difficult].MAE, group[~group.simulated_difficult].MAE
            rows.append({"distance_group": str(group.distance_group.iloc[0]), "region": group.region.iloc[0], "high_n": len(hi), "low_n": len(lo), "mae_difference_high_minus_low": hi.mean() - lo.mean()})
    contrast = pd.DataFrame(rows); contrast.to_csv(TABLES / "difficulty_distance_region_matched_contrasts.csv", index=False)
    # Standardized OLS with distance and country indicators controls their shared spatial structure.
    use = station.dropna(subset=["MAE", "no2", "population", "persistent_frequency"]).copy()
    use["log_no2"] = np.log1p(np.maximum(use.no2, 0)); use["log_population"] = np.log1p(np.maximum(use.population, 0))
    cols = ["persistent_frequency", "log_no2", "log_population", "nearest_training_station_km"]
    z = (use[cols] - use[cols].mean()) / use[cols].std(ddof=0)
    D = pd.get_dummies(use.country_a3, drop_first=True, dtype=float)
    design = np.c_[np.ones(len(use)), z.values, D.values]
    beta = np.linalg.lstsq(design, ((use.MAE - use.MAE.mean()) / use.MAE.std(ddof=0)).values, rcond=None)[0]
    effects = pd.DataFrame({"factor": cols, "standardized_association_with_station_MAE": beta[1:1 + len(cols)], "n_stations": len(use), "controls": "nearest-station distance and country fixed effects; NO2 and population jointly included"})
    effects.to_csv(TABLES / "factor_associations_controlled.csv", index=False)
    station.to_csv(TABLES / "station_difficulty_and_factor_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 5.7)); image = ax.pcolormesh(field.lon, field.lat, field.values * 100, shading="auto", cmap="magma_r", alpha=.72); sc = ax.scatter(station.longitude, station.latitude, c=station.MAE, s=30, cmap="viridis", edgecolor="white", linewidth=.35)
    ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)", title="Simulated persistent difficulty background with observed-site MAE"); fig.colorbar(image, ax=ax, label="Simulated high-MAE frequency (%)"); fig.colorbar(sc, ax=ax, label="Whole-station held-out MAE (µg m⁻³)"); save(fig, "05_persistent_difficulty_and_real_station_mae")
    fig, ax = plt.subplots(figsize=(7.5, 4.6)); ax.barh(effects.factor, effects.standardized_association_with_station_MAE, color="#7570b3"); ax.axvline(0, color="k", lw=.8); ax.set(xlabel="Standardized association with station MAE", title="Associations after distance and region control"); save(fig, "06_factor_associations")


def report() -> None:
    path = HERE / "RESULTS.md"
    path.write_text("""# TROPOMI + 真实站点空间验证结果

## 验证距离覆盖

空间折由位置、1°站点网格约束及欧洲陆地网格距离分布匹配选择；不使用O₃目标或模型特征。距离覆盖统计与KS/Wasserstein匹配诊断见 `outputs/tables/distance_matching_summary.json` 和图01。超过真实站点距离覆盖的陆地区间明确列出，不能外推为已验证精度。

## 真实空间精度

图02和 `spatial_cv_metrics.csv` 是五折整站留出结果；它与 `troopomiTrain` 的随机站点—日期插补结果是不同验证对象，未合并报告。站点误差仅绘制于有真实观测的位置，未插值为全域真实误差。

## 距离与密度规律

图03使用“留出站点至最近训练站距离”；它不是44档CAMS模拟实验中的平均站间距。平台判据在分析前固定于 `distance_platform_decision.json`，仅在有足够站点支持时描述。图04是独立的真实站点嵌套网络重训实验，不预设34.65 km平台复现。

## 困难区一致性与因素关联

图05将新版“各距离组内MAE最高10%”模拟频率作为背景，点为实测站整站留出MAE。困难区比较按距离和地区分层；NO₂代理、人口及辅助变量的结果仅报告关联，并联合控制距离和地区，不能作为因果归因。

## 范围限制

本验证仅覆盖陆地真实监测站；不验证海洋偏差。由于CAMS模拟与真实观测的目标数据不同，二者MAE数值不直接比较。
""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--force-cache", action="store_true"); parser.add_argument("--estimators", type=int, default=700); args = parser.parse_args()
    for p in (TABLES, FIGS, CACHE): p.mkdir(parents=True, exist_ok=True)
    if not FOLD_FILE.exists(): raise FileNotFoundError("Run prepare_spatial_folds.py first")
    folds = pd.read_csv(FOLD_FILE); data = cache_all_station_samples(args.force_cache)
    raw = run_spatial_cv(data, folds, args.estimators); pred = add_station_metadata(raw, folds)
    station = plot_spatial_results(pred); distance_analysis(pred, station)
    density_experiment(data, pred, folds, max(350, args.estimators // 2))
    persistent_and_factors(pred, station, data); report()


if __name__ == "__main__":
    main()