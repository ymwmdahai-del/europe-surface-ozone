#!/usr/bin/env python3
"""Explain persistent grid-cell MAE after controlling for network density and station distance.

For each of the 44 density levels and three nested-network repeats, grid cells are
stratified into 20 quantiles of distance to their nearest training station.  The
highest-MAE fifth within each stratum is flagged.  The script then compares high
and low quartiles of four explanatory factors within the same strata, estimates
spatial-block-bootstrap confidence intervals, and fits a compact fixed-effect OLS
check.  All outputs are written next to this script.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
GRID_MAE_PATH = CODE / "inflectionPoint/accuracyPoint/Europe/grid_mae_by_density.nc"
STATIC_PATH = CODE / "xgboostTrain/cache/static_features.nc"
DYNAMIC_DIR = CODE / "xgboostTrain/cache/dynamic"
SPLITS_PATH = CODE / "xgboostTrain/outputs/splits/date_splits.csv"
NETWORK_DIR = CODE / "siteDensitySimulation/cache/networks"
EARTH_RADIUS_KM = 6371.0088
N_DENSITIES = 44
N_REPEATS = 3
N_DISTANCE_GROUPS = 20
HIGH_ERROR_FRACTION = 0.20
QUARTILE = 0.25
BLOCK_DEGREES = 2.0
BOOTSTRAP_REPLICATES = 500
REGRESSION_SAMPLE_PER_SCENARIO = 1000
RNG_SEED = 20260920


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_test_dates() -> list[np.datetime64]:
    with SPLITS_PATH.open(encoding="utf-8", newline="") as stream:
        dates = [np.datetime64(row["date"]) for row in csv.DictReader(stream) if row["split"] == "test"]
    if len(dates) != 146:
        raise ValueError(f"Expected 146 fixed test dates, found {len(dates)}")
    return sorted(dates)


def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_r, lon_r = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)))


def read_nested_sites() -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for repeat in range(1, N_REPEATS + 1):
        path = NETWORK_DIR / f"repeat_{repeat:02d}_sites.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows.sort(key=lambda row: int(row["rank"]))
        result[repeat] = np.asarray([(float(row["lat"]), float(row["lon"])) for row in rows], dtype=float)
        if result[repeat].shape[0] < 109835:
            raise ValueError(f"Incomplete nested site sequence: {path}")
    return result


def terrain_relief(elevation: np.ndarray) -> np.ndarray:
    """Local 3×3-cell elevation SD, a reproducible 0.3° terrain-relief measure."""
    valid = np.isfinite(elevation).astype(float)
    values = np.where(np.isfinite(elevation), elevation, 0.0)
    count = uniform_filter(valid, size=3, mode="nearest") * 9.0
    mean = uniform_filter(values, size=3, mode="nearest") * 9.0 / np.maximum(count, 1.0)
    mean_sq = uniform_filter(values ** 2, size=3, mode="nearest") * 9.0 / np.maximum(count, 1.0)
    return np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0))


def relative_humidity_percent(temperature_k: np.ndarray, dewpoint_k: np.ndarray) -> np.ndarray:
    temperature_c = temperature_k - 273.15
    dewpoint_c = dewpoint_k - 273.15
    exponent = 17.625 * dewpoint_c / (243.04 + dewpoint_c) - 17.625 * temperature_c / (243.04 + temperature_c)
    return np.clip(100.0 * np.exp(exponent), 0.0, 100.0)


def temporal_fields(lat: np.ndarray, lon: np.ndarray, test_dates: list[np.datetime64]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return test-period mean O3/NO2/RH and temporal SD of 2 m temperature."""
    names = ("CAMS_tc_o3", "CAMS_tcno2", "t2m", "relative_humidity")
    sums = {name: np.zeros((lat.size, lon.size), dtype=np.float64) for name in names}
    squares = {name: np.zeros((lat.size, lon.size), dtype=np.float64) for name in ("t2m",)}
    counts = {name: np.zeros((lat.size, lon.size), dtype=np.uint16) for name in names}
    for path in sorted(DYNAMIC_DIR.glob("dynamic_features_*.nc")):
        with xr.open_dataset(path) as source:
            available = np.asarray(source.time.values).astype("datetime64[D]")
            positions = np.flatnonzero(np.isin(available, np.asarray(test_dates, dtype="datetime64[D]")))
            if not positions.size:
                continue
            if not (np.allclose(source.lat.values, lat) and np.allclose(source.lon.values, lon)):
                raise ValueError(f"Coordinate mismatch in {path}")
            fields = {
                "CAMS_tc_o3": np.asarray(source["CAMS_tc_o3"].isel(time=positions).values, dtype=np.float64),
                "CAMS_tcno2": np.asarray(source["CAMS_tcno2"].isel(time=positions).values, dtype=np.float64),
                "t2m": np.asarray(source["t2m"].isel(time=positions).values, dtype=np.float64),
                "d2m": np.asarray(source["d2m"].isel(time=positions).values, dtype=np.float64),
            }
            fields["relative_humidity"] = relative_humidity_percent(fields["t2m"], fields["d2m"])
            for name in names:
                values = fields[name]
                finite = np.isfinite(values)
                sums[name] += np.where(finite, values, 0.0).sum(axis=0)
                if name in squares:
                    squares[name] += np.where(finite, values ** 2, 0.0).sum(axis=0)
                counts[name] += finite.sum(axis=0).astype(np.uint16)
    if any(int(count.max()) != len(test_dates) for count in counts.values()):
        raise ValueError("Dynamic input does not cover every fixed test date")
    means = {name: np.divide(sums[name], counts[name], out=np.full((lat.size, lon.size), np.nan),
                             where=counts[name] > 0) for name in names}
    temperature_second = np.divide(squares["t2m"], counts["t2m"], out=np.full((lat.size, lon.size), np.nan),
                                   where=counts["t2m"] > 0)
    temperature_sd = np.sqrt(np.maximum(temperature_second - means["t2m"] ** 2, 0.0))
    return means["CAMS_tc_o3"], means["CAMS_tcno2"], temperature_sd, means["relative_humidity"]


def zscore(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=np.float64)
    selected = values[mask & np.isfinite(values)]
    result[mask] = (values[mask] - selected.mean()) / selected.std(ddof=0)
    return result


def quantile_groups(values: np.ndarray, bins: int) -> np.ndarray:
    """Assign equal-count groups, deterministically breaking tied distances by index."""
    order = np.argsort(values, kind="stable")
    groups = np.empty(values.size, dtype=int)
    groups[order] = np.arange(values.size) * bins // values.size
    return groups


def group_masks(values: np.ndarray, fraction: float = QUARTILE) -> tuple[np.ndarray, np.ndarray]:
    low, high = np.quantile(values, [fraction, 1.0 - fraction])
    return values <= low, values >= high


def block_ids(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return (np.floor((lat - lat.min()) / BLOCK_DEGREES).astype(int) * 1000 +
            np.floor((lon - lon.min()) / BLOCK_DEGREES).astype(int))


def spatial_block_bootstrap(rows: list[dict], point_estimate: float, rng: np.random.Generator) -> tuple[float, float]:
    blocks = np.asarray(sorted({int(row["block_id"]) for row in rows}), dtype=int)
    if blocks.size < 10:
        return float("nan"), float("nan")
    by_block = {block: np.asarray([float(row["percent_change"]) for row in rows if int(row["block_id"]) == block]) for block in blocks}
    replicates = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for i in range(BOOTSTRAP_REPLICATES):
        drawn = rng.choice(blocks, size=blocks.size, replace=True)
        replicates[i] = np.median(np.concatenate([by_block[block] for block in drawn]))
    return float(np.quantile(replicates, 0.025)), float(np.quantile(replicates, 0.975))


def standardized_ols(samples: list[np.ndarray], names: list[str]) -> list[dict]:
    data = np.concatenate(samples, axis=0)
    if len(names) != 6:
        raise ValueError(f"Expected names for mean O3 and five explanatory factors, got {len(names)}")
    y = np.log(data[:, 0])
    density = data[:, 1].astype(int)
    log_distance = np.log1p(data[:, 2])
    continuous = data[:, 3:9]
    continuous = (continuous - continuous.mean(axis=0)) / continuous.std(axis=0, ddof=0)
    fixed_effects = np.zeros((data.shape[0], N_DENSITIES - 1), dtype=float)
    nonzero = density > 1
    fixed_effects[np.flatnonzero(nonzero), density[nonzero] - 2] = 1.0
    design = np.column_stack((np.ones(data.shape[0]), fixed_effects, log_distance, continuous))
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    dof = design.shape[0] - design.shape[1]
    covariance = (residual @ residual / dof) * np.linalg.inv(design.T @ design)
    se = np.sqrt(np.diag(covariance))
    start = 1 + (N_DENSITIES - 1) + 1
    return [
        {"factor": name, "standardized_log_mae_coefficient": float(beta[start + i]),
         "standard_error": float(se[start + i]),
         "ci95_low": float(beta[start + i] - 1.96 * se[start + i]),
         "ci95_high": float(beta[start + i] + 1.96 * se[start + i]),
         "n_sampled_grid_scenarios": int(data.shape[0])}
        for i, name in enumerate(names)
    ]


def fit_mae_driver_model(samples: list[np.ndarray], sample_blocks: list[np.ndarray], output: Path,
                         rng: np.random.Generator) -> dict:
    """Fit a spatially held-out XGBoost model and report native TreeSHAP effects."""
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("SHAP/importance outputs require xgboost; install xgboost>=3.0,<4") from exc

    data = np.concatenate(samples, axis=0)
    blocks = np.concatenate(sample_blocks, axis=0)
    y = np.log(data[:, 0])
    feature_names = ["Density level (control)", "Nearest-station distance (control)",
                     "Mean O₃ (control)", "NO₂ pollution proxy", "Population density",
                     "Temperature variability", "Relative humidity", "Terrain relief"]
    X = np.column_stack((data[:, 1], np.log1p(data[:, 2]), data[:, 3], data[:, 4:9]))

    unique_blocks = np.unique(blocks)
    test_blocks = rng.choice(unique_blocks, size=max(1, round(unique_blocks.size * 0.2)), replace=False)
    test_mask = np.isin(blocks, test_blocks)
    train_x, test_x = X[~test_mask], X[test_mask]
    train_y, test_y = y[~test_mask], y[test_mask]
    if test_x.shape[0] < 100 or train_x.shape[0] < 100:
        raise ValueError("Not enough spatially sampled data for the SHAP model")

    model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=500, max_depth=5,
                             learning_rate=0.04, min_child_weight=10, subsample=0.8,
                             colsample_bytree=0.9, reg_lambda=5.0, tree_method="hist",
                             n_jobs=-1, random_state=RNG_SEED)
    model.fit(train_x, train_y, verbose=False)
    booster = model.get_booster()
    booster.save_model(output / "mae_driver_xgboost.json")
    contributions = booster.predict(xgb.DMatrix(test_x), pred_contribs=True)
    shap_values = contributions[:, :-1]
    abs_mean = np.mean(np.abs(shap_values), axis=0)
    gain_by_name = booster.get_score(importance_type="gain")
    gain = np.asarray([gain_by_name.get(f"f{i}", 0.0) for i in range(len(feature_names))], dtype=float)
    gain_pct = gain / gain.sum() * 100 if gain.sum() > 0 else np.zeros_like(gain)
    shap_pct = abs_mean / abs_mean.sum() * 100 if abs_mean.sum() > 0 else np.zeros_like(abs_mean)
    importance_rows = [{"feature": name, "mean_abs_shap_log_mae": float(abs_mean[i]),
                        "mean_abs_shap_percent": float(shap_pct[i]), "mean_shap_log_mae": float(shap_values[:, i].mean()),
                        "xgboost_gain": float(gain[i]), "xgboost_gain_percent": float(gain_pct[i]),
                        "spatial_test_samples": int(test_x.shape[0]), "spatial_test_blocks": int(test_blocks.size)}
                       for i, name in enumerate(feature_names)]
    write_csv(output / "mae_driver_feature_importance.csv", importance_rows)
    plot_shap_summary(test_x, shap_values, feature_names, output, rng)
    plot_feature_importance(importance_rows, output)

    prediction = contributions.sum(axis=1)
    residual = test_y - prediction
    total = np.sum((test_y - test_y.mean()) ** 2)
    return {"model": "XGBoost with native TreeSHAP contributions", "target": "log(grid MAE)",
            "features": feature_names, "train_samples": int(train_x.shape[0]),
            "spatial_test_samples": int(test_x.shape[0]), "spatial_test_blocks": int(test_blocks.size),
            "spatial_holdout_fraction": float(test_blocks.size / unique_blocks.size),
            "spatial_test_r2": float(1.0 - np.sum(residual ** 2) / total) if total > 0 else None,
            "interpretation_note": "Importance and SHAP summarize fitted associations, not causal effects. NO2 is a CAMS column proxy, temperature is test-period t2m SD, and relative humidity is the test-period mean computed daily from t2m/d2m. Density, distance and mean O3 are controls; spatial blocks are held out.",
            "feature_importance": importance_rows}


def plot_shap_summary(features: np.ndarray, shap_values: np.ndarray, names: list[str],
                      output: Path, rng: np.random.Generator) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(np.mean(np.abs(shap_values), axis=0))
    sample_size = min(5000, features.shape[0])
    chosen = rng.choice(features.shape[0], size=sample_size, replace=False)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    cmap = plt.get_cmap("coolwarm")
    for position, feature_index in enumerate(order):
        values = features[chosen, feature_index]
        low, high = np.quantile(features[:, feature_index], [0.02, 0.98])
        color_values = np.clip((values - low) / max(high - low, 1e-12), 0, 1)
        y = position + rng.uniform(-0.28, 0.28, size=sample_size)
        ax.scatter(shap_values[chosen, feature_index], y, c=color_values, cmap=cmap,
                   vmin=0, vmax=1, s=7, alpha=0.48, linewidths=0, rasterized=True)
    ax.axvline(0, color="0.4", ls="--", lw=1)
    ax.set_yticks(np.arange(len(order)), [names[i] for i in order])
    ax.set_xlabel("SHAP value: contribution to predicted log(MAE)")
    ax.set_title("SHAP summary of grid-cell MAE drivers (spatial holdout)")
    ax.grid(axis="x", alpha=0.22)
    scalar = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    scalar.set_array([])
    fig.colorbar(scalar, ax=ax, pad=0.02, label="Feature value (low → high)")
    fig.text(0.5, 0.01, "Positive SHAP increases predicted MAE; negative SHAP decreases it. Controls are shown for context.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"mae_driver_shap_summary.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


def plot_feature_importance(rows: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(rows, key=lambda row: row["mean_abs_shap_percent"])
    names = [row["feature"] for row in ordered]
    shap_share = [row["mean_abs_shap_percent"] for row in ordered]
    gain_share = [row["xgboost_gain_percent"] for row in ordered]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    height = 0.36
    ax.barh(y - height / 2, shap_share, height, color="#1f4e79", label="Mean |SHAP| share")
    ax.barh(y + height / 2, gain_share, height, color="#e6a23c", label="XGBoost gain share")
    ax.set_yticks(y, names)
    ax.set_xlabel("Relative importance (%)")
    ax.set_title("Relative variable importance for grid-cell MAE")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(frameon=False)
    fig.text(0.5, 0.01, "Mean |SHAP| measures average contribution magnitude; gain measures split improvement.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"mae_driver_feature_importance.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


def draw_effect_panel(ax, rows: list[dict], factor_tail_fraction: float) -> None:
    # Match the map panels' geographic plotting-box aspect (latitude span / longitude span).
    ax.set_box_aspect(0.6)
    ordered = ["NO₂ pollution proxy", "Population density", "Temperature variability", "Relative humidity", "Terrain relief"]
    labels = ordered
    lookup = {row["factor"]: row for row in rows}
    y = np.arange(len(ordered))
    x = np.asarray([lookup[name]["median_percent_change"] for name in ordered])
    low = np.asarray([lookup[name]["ci95_low"] for name in ordered])
    high = np.asarray([lookup[name]["ci95_high"] for name in ordered])
    ax.axvline(0, color="0.35", lw=1.0, ls="--", label="No MAE change")
    ax.errorbar(x, y, xerr=np.vstack((np.maximum(x - low, 0.0), np.maximum(high - x, 0.0))),
                fmt="o", color="#1f4e79", capsize=3, lw=1.5,
                label="Point: MAE change; line: 95% CI")
    for value, position in zip(x, y):
        ax.annotate(f"{value:+.2f}%", xy=(value, position), xytext=(0, 11 if value < 0.0 or value < 2.0 else -13),
                    textcoords="offset points", ha="center", va="center", color="#1f4e79",
                    fontsize=8, fontweight="semibold",
                    bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.88})
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("High-value vs low-value MAE change (%)", fontsize=9)
    tail_percent = 100 * factor_tail_fraction
    ax.set_title(f"(a) Matched factor MAE change ({tail_percent:g}% tails)", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.9)


def plot_maps(lat: np.ndarray, lon: np.ndarray, mask: np.ndarray, frequency: np.ndarray,
              population: np.ndarray, no2: np.ndarray, relief: np.ndarray,
              effects: list[dict], factor_tail_fraction: float, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = [np.log10(np.maximum(population, 0.0) + 1.0), no2, relief]
    titles = ["(b) Population density", "(c) Mean CAMS NO₂ column", "(d) Terrain relief (3×3-cell SD)"]
    labels = ["log₁₀(population + 1)", "NO₂ column", "Elevation SD (m)"]
    cmaps = ["viridis", "magma", "terrain"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    draw_effect_panel(axes[0, 0], effects, factor_tail_fraction)
    for ax, field, title, label, cmap in zip(axes.flat[1:], fields, titles, labels, cmaps):
        values = np.where(mask, field, np.nan)
        finite = values[np.isfinite(values)]
        vmin, vmax = np.quantile(finite, [0.02, 0.98])
        image = ax.pcolormesh(lon, lat, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(image, ax=ax, shrink=0.82, label=label)
    fig.suptitle("Persistent prediction difficulty and explanatory spatial patterns", y=0.98)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"persistent_high_error_four_panel.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


def plot_effects(rows: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = ["NO₂ pollution proxy", "Population density", "Temperature variability", "Relative humidity", "Terrain relief"]
    lookup = {row["factor"]: row for row in rows}
    y = np.arange(len(ordered))
    x = np.asarray([lookup[name]["median_percent_change"] for name in ordered])
    low = np.asarray([lookup[name]["ci95_low"] for name in ordered])
    high = np.asarray([lookup[name]["ci95_high"] for name in ordered])
    fig, ax = plt.subplots(figsize=(9.3, 5.3))
    ax.axvline(0, color="0.35", lw=1.2, ls="--", label="No MAE change")
    ax.errorbar(x, y, xerr=np.vstack((np.maximum(x - low, 0.0), np.maximum(high - x, 0.0))),
                fmt="o", color="#1f4e79", capsize=4, lw=1.7,
                label="Point: MAE change; line: 95% CI")
    for value, position in zip(x, y):
        label = f"{value:+.2f}%"
        # Put the two small effects above their points and the two larger effects
        # below, so value labels neither cover the confidence intervals nor factors.
        vertical_offset = 15 if np.isclose(value, -0.5911701452671038) or np.isclose(value, 0.9916798735027846) else -20
        ax.annotate(label, xy=(value, position), xytext=(0, vertical_offset), textcoords="offset points",
                    ha="center", va="center", color="#1f4e79", fontsize=10, fontweight="semibold",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.88})
    ax.set_yticks(y, ordered)
    ax.invert_yaxis()
    ax.set_xlabel("High-value versus low-value group MAE change (%)")
    ax.set_title("MAE difference after matching density and nearest-station distance")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.text(0.5, 0.01,
             "Positive: high-value areas are harder to predict; negative: no evidence that higher values increase MAE.",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"matched_factor_mae_differences.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--factor-tail-fraction", type=float, default=QUARTILE,
                        help="Fraction used for each low/high factor tail (default: 0.25)")
    args = parser.parse_args()
    if not 0.0 < args.factor_tail_fraction < 0.5:
        parser.error("--factor-tail-fraction must be between 0 and 0.5")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    test_dates = read_test_dates()
    with xr.open_dataset(GRID_MAE_PATH) as source:
        ds = source.load()
    with xr.open_dataset(STATIC_PATH) as source:
        static = source.load()
    lat, lon = np.asarray(ds.lat.values), np.asarray(ds.lon.values)
    if not (np.allclose(static.lat.values, lat) and np.allclose(static.lon.values, lon)):
        raise ValueError("Static features and MAE grid coordinates differ")
    land = np.asarray(ds.europe_land.values, dtype=bool)
    population = np.asarray(static["Population_2023"].values, dtype=float)
    elevation = np.asarray(static["elevation"].values, dtype=float)
    relief = terrain_relief(elevation)
    mean_o3, no2, temperature_sd, relative_humidity = temporal_fields(lat, lon, test_dates)
    factors = {
        "NO₂ pollution proxy": np.log1p(np.maximum(no2, 0.0)),
        "Population density": np.log1p(population),
        "Temperature variability": temperature_sd,
        "Relative humidity": relative_humidity,
        "Terrain relief": relief,
    }
    if any(not np.isfinite(field[land]).all() for field in [mean_o3, *factors.values()]):
        raise ValueError("At least one explanatory field is non-finite on Europe land")

    rows_lat, rows_lon = np.meshgrid(lat, lon, indexing="ij")
    grid_xyz = xyz(rows_lat[land], rows_lon[land])
    grid_positions = np.flatnonzero(land.ravel())
    local_blocks = block_ids(rows_lat[land], rows_lon[land])
    sites = read_nested_sites()
    site_counts = np.asarray(ds.site_count.values, dtype=int)
    grid_mae = np.asarray(ds.grid_mae.values, dtype=float)
    flags = np.zeros(land.size, dtype=np.uint16)
    coverage = np.zeros(land.size, dtype=np.uint16)
    stratum_effects: dict[str, list[dict]] = {name: [] for name in factors}
    block_effects: dict[str, list[dict]] = {name: [] for name in factors}
    regression_samples: list[np.ndarray] = []
    regression_sample_blocks: list[np.ndarray] = []

    flat_factor = {name: values[land] for name, values in factors.items()}
    flat_o3 = mean_o3[land]
    for density_position, site_count in enumerate(site_counts):
        for repeat_position in range(N_REPEATS):
            tree = cKDTree(xyz(sites[repeat_position + 1][:site_count, 0], sites[repeat_position + 1][:site_count, 1]))
            chord, _ = tree.query(grid_xyz, k=1, workers=-1)
            distance = EARTH_RADIUS_KM * 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
            mae = grid_mae[density_position, repeat_position].ravel()[grid_positions]
            valid = np.isfinite(mae)
            coverage[grid_positions[valid]] += 1
            distance_group = np.full(mae.shape, -1, dtype=int)
            distance_group[valid] = quantile_groups(distance[valid], N_DISTANCE_GROUPS)
            high_error = np.zeros(mae.shape, dtype=bool)
            for group in range(N_DISTANCE_GROUPS):
                members = valid & (distance_group == group)
                cutoff = np.quantile(mae[members], 1.0 - HIGH_ERROR_FRACTION)
                high_error[members] = mae[members] >= cutoff
            flags[grid_positions[high_error]] += 1

            sample_pool = np.flatnonzero(valid)
            chosen = rng.choice(sample_pool, size=min(REGRESSION_SAMPLE_PER_SCENARIO, sample_pool.size), replace=False)
            regression_samples.append(np.column_stack((mae[chosen], np.full(chosen.size, density_position + 1), distance[chosen],
                                                        flat_o3[chosen], *(flat_factor[name][chosen] for name in factors))))
            regression_sample_blocks.append(local_blocks[chosen])
            for group in range(N_DISTANCE_GROUPS):
                members = valid & (distance_group == group)
                for name, values in flat_factor.items():
                    low, high = group_masks(values[members], args.factor_tail_fraction)
                    member_positions = np.flatnonzero(members)
                    low_positions, high_positions = member_positions[low], member_positions[high]
                    low_mae, high_mae = float(np.median(mae[low_positions])), float(np.median(mae[high_positions]))
                    effect = 100.0 * (high_mae - low_mae) / low_mae
                    stratum_effects[name].append({"density_index": density_position + 1, "repeat": repeat_position + 1,
                                                  "distance_group": group + 1, "low_group_median_mae": low_mae,
                                                  "high_group_median_mae": high_mae, "percent_change": effect})
                    for block in np.unique(local_blocks[members]):
                        in_block = members & (local_blocks == block)
                        b_low, b_high = group_masks(values[in_block], args.factor_tail_fraction)
                        b_positions = np.flatnonzero(in_block)
                        if b_low.sum() >= 3 and b_high.sum() >= 3:
                            low_value, high_value = np.median(mae[b_positions[b_low]]), np.median(mae[b_positions[b_high]])
                            if low_value > 0:
                                block_effects[name].append({"block_id": int(block), "density_index": density_position + 1,
                                                            "repeat": repeat_position + 1, "distance_group": group + 1,
                                                            "percent_change": float(100.0 * (high_value - low_value) / low_value)})
            print(f"Processed density {density_position + 1:02d}/{N_DENSITIES}, repeat {repeat_position + 1}/{N_REPEATS}", flush=True)

    frequency = np.full(land.size, np.nan, dtype=float)
    frequency[grid_positions] = flags[grid_positions] / (N_DENSITIES * N_REPEATS)
    frequency = frequency.reshape(land.shape)
    coverage_grid = np.full(land.size, np.nan, dtype=float)
    coverage_grid[grid_positions] = coverage[grid_positions]
    coverage_grid = coverage_grid.reshape(land.shape)
    out_ds = xr.Dataset(
        {"persistent_high_error_frequency": (("lat", "lon"), frequency.astype(np.float32)),
         "high_error_count": (("lat", "lon"), flags.reshape(land.shape)),
         "scenario_coverage": (("lat", "lon"), coverage_grid.astype(np.float32)),
         "europe_land": (("lat", "lon"), land.astype(np.uint8))}, coords={"lat": lat, "lon": lon},
        attrs={"definition": "Within each density × repeat scenario, highest-MAE 20% among 20 nearest-training-station-distance quantiles.",
               "frequency_denominator": N_DENSITIES * N_REPEATS, "distance_quantile_groups": N_DISTANCE_GROUPS,
               "high_error_fraction_per_distance_group": HIGH_ERROR_FRACTION, "created_utc": datetime.now(timezone.utc).isoformat()})
    out_ds.to_netcdf(output / "persistent_high_error_frequency.nc")

    summary_rows = []
    for name in factors:
        write_csv(output / f"stratified_effects_{name.lower().replace('₂', '2').replace(' ', '_')}.csv", stratum_effects[name])
        # Use the same spatially local contrast as the block bootstrap estimator.
        point = float(np.median([row["percent_change"] for row in block_effects[name]]))
        ci_low, ci_high = spatial_block_bootstrap(block_effects[name], point, rng)
        summary_rows.append({"factor": name, "median_percent_change": point, "ci95_low": ci_low, "ci95_high": ci_high,
                             "n_density_repeat_distance_strata": len(stratum_effects[name]),
                             "n_spatial_blocks": len({row['block_id'] for row in block_effects[name]}),
                             "bootstrap_replicates": BOOTSTRAP_REPLICATES})
    write_csv(output / "factor_effect_summary.csv", summary_rows)
    regression = standardized_ols(regression_samples, ["Mean O₃ (control)", "NO₂ pollution proxy", "Population density",
                                                       "Temperature variability", "Relative humidity", "Terrain relief"])
    write_csv(output / "standardized_regression_coefficients.csv", regression)
    explanation = fit_mae_driver_model(regression_samples, regression_sample_blocks, output, rng)
    plot_maps(lat, lon, land, frequency, population, no2, relief, summary_rows, args.factor_tail_fraction, output)
    plot_effects(summary_rows, output)
    summary = {"inputs": {"grid_mae": str(GRID_MAE_PATH), "static_features": str(STATIC_PATH), "dynamic_directory": str(DYNAMIC_DIR)},
               "design": {"scenarios": N_DENSITIES * N_REPEATS, "density_levels": N_DENSITIES, "repeats": N_REPEATS,
                          "distance_groups": N_DISTANCE_GROUPS, "high_error_fraction": HIGH_ERROR_FRACTION,
                          "factor_tail_fraction": args.factor_tail_fraction,
                          "factor_value_quantiles": [args.factor_tail_fraction, 1 - args.factor_tail_fraction],
                          "spatial_block_degrees": BLOCK_DEGREES,
                          "pollution_indicator": "test-period mean CAMS total-column NO₂ (proxy; not NOx or an emission inventory)",
                          "temperature_indicator": "test-period temporal standard deviation of 2 m temperature (K)",
                          "relative_humidity_indicator": "test-period mean daily relative humidity (%) computed from 2 m temperature and dewpoint"},
               "factor_effects": summary_rows, "regression": regression, "mae_driver_model": explanation}
    (output / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
