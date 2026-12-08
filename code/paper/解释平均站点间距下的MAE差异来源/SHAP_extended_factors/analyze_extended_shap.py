#!/usr/bin/env python3
"""Explain independent-test grid ozone MAE with spatially held-out TreeSHAP."""
from pathlib import Path
import csv
import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import box
import cartopy.io.shapereader as shpreader
import xarray as xr
import xgboost as xgb

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
CODE = PROJECT.parents[1]
spec = importlib.util.spec_from_file_location("previous_error_analysis", PROJECT / "analyze_equal_spacing_error_drivers.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
SEED, THREADS = 20260920, 8
# key, paper label, units, factor family; the final three are controls.
FEATURES = [
    ("no2", "NO₂ column proxy", "DU", "NO2 proxy"),
    ("population", "Population density", "persons km-2", "Population"),
    ("elevation", "Surface elevation", "m", "Elevation"),
    ("radiation", "Clear-sky solar radiation", "J m-2", "Solar radiation"),
    ("hcho", "HCHO column background", "DU", "Chemical background"),
    ("co", "CO column background", "DU", "Chemical background"),
    ("ndvi", "Vegetation greenness (NDVI)", "1", "Vegetation / land cover"),
    ("forest", "Forest cover fraction", "1", "Vegetation / land cover"),
    ("cropland", "Cropland cover fraction", "1", "Vegetation / land cover"),
    ("urban", "Urban cover fraction", "1", "Vegetation / land cover"),
    ("relief", "Local terrain relief", "m", "Local heterogeneity / coast"),
    ("no2_sd", "Local NO₂ spatial variability", "DU", "Local heterogeneity / coast"),
    ("entropy", "Land-cover diversity", "1", "Local heterogeneity / coast"),
    ("coast", "Distance to coastline", "km", "Local heterogeneity / coast"),
    ("density", "Station density level (control)", "level", "Control"),
    ("distance", "Nearest-station distance (control)", "log1p(km)", "Control"),
    ("o3", "Total O₃ column (control)", "DU", "Control"),
]
N_MAIN = 14
COLORS = LinearSegmentedColormap.from_list("blue_coral", ["#2c7fb8", "#f7f7f7", "#d95f5f"])


def log(message):
    print(message, flush=True)


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def temporal_means(lat, lon, dates):
    variables = {"no2": "CAMS_tcno2", "hcho": "CAMS_tchcho", "co": "CAMS_tc_co",
                 "radiation": "ssrdc", "o3": "CAMS_tc_o3", "ndvi": "MODIS_NDVI"}
    shape = (len(lat), len(lon))
    sums = {key: np.zeros(shape, dtype=float) for key in variables}
    counts = {key: np.zeros(shape, dtype=np.uint16) for key in variables}
    sources = []
    date_set = np.asarray(dates, dtype="datetime64[D]")
    paths = sorted(base.DYNAMIC_DIR.glob("dynamic_features_*.nc"))
    paths += sorted((CODE / "xgboostTrain/cache/slow").glob("slow_features_*.nc"))
    coverage = {key: set() for key in variables}
    for path in paths:
        with xr.open_dataset(path) as ds:
            available = ds.time.values.astype("datetime64[D]")
            positions = np.flatnonzero(np.isin(available, date_set))
            if not positions.size:
                continue
            np.testing.assert_allclose(ds.lat, lat)
            np.testing.assert_allclose(ds.lon, lon)
            used = []
            for key, name in variables.items():
                if name not in ds:
                    continue
                data = np.asarray(ds[name].isel(time=positions).values, dtype=float)
                valid = np.isfinite(data)
                sums[key] += np.where(valid, data, 0).sum(axis=0)
                counts[key] += valid.sum(axis=0).astype(np.uint16)
                coverage[key].update(map(str, available[positions]))
                used.append(name)
            if used:
                sources.append({"path": str(path), "bytes": path.stat().st_size,
                                "mtime_ns": path.stat().st_mtime_ns, "variables": used,
                                "test_dates": list(map(str, available[positions]))})
                log(f"Aggregated {path.name}: {len(positions)} test dates")
    for key in variables:
        assert coverage[key] == set(map(str, date_set)), f"Incomplete dates for {key}"
    means = {key: np.divide(sums[key], counts[key], out=np.full(shape, np.nan),
                           where=counts[key] > 0) for key in variables}
    return means, counts, sources


def coast_distance(lat, lon):
    path = Path(shpreader.natural_earth("50m", "physical", "coastline"))
    region = box(-55, 15, 75, 88)
    coordinates = []
    for geometry in shpreader.Reader(path).geometries():
        if geometry.intersects(region):
            clipped = geometry.intersection(region)
            coordinates.append(shapely.get_coordinates(shapely.segmentize(clipped, 0.01)))
    coast = np.concatenate(coordinates)
    tree = cKDTree(base.xyz(coast[:, 1], coast[:, 0]))
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    chord, _ = tree.query(base.xyz(yy.ravel(), xx.ravel()), workers=THREADS)
    distance = 6371.0088 * 2 * np.arcsin(np.clip(chord / 2, 0, 1))
    return distance.reshape(yy.shape), str(path), len(coast)


def build_fields(ds, dates):
    lat, lon = ds.lat.values, ds.lon.values
    land = ds.europe_land.values.astype(bool)
    with xr.open_dataset(base.STATIC_PATH) as static:
        static = static.load()
    np.testing.assert_allclose(static.lat, lat)
    np.testing.assert_allclose(static.lon, lon)
    fields, counts, sources = temporal_means(lat, lon, dates)
    years, year_counts = np.unique(np.asarray(dates).astype("datetime64[Y]"), return_counts=True)
    population = np.zeros(land.shape, dtype=float)
    for year, count in zip(years, year_counts):
        population += static[f"Population_{str(year)}"].values * (count / len(dates))
    area = ds.cell_area_km2.values
    assert np.isfinite(area[land]).all() and (area[land] > 0).all()
    fields["population"] = population / area
    fields["elevation"] = static.elevation.values.astype(float)
    for name in ["forest", "cropland", "urban"]:
        source = "LC_crop" if name == "cropland" else "LC_" + name
        fields[name] = static[source].values.astype(float)
    cover_names = ["forest", "shrub", "grass", "crop", "urban", "barren", "water", "wetland"]
    fractions = np.stack([static["LC_" + name].values for name in cover_names]).astype(float)
    np.testing.assert_allclose(fractions[:, land].sum(axis=0), 1, atol=1e-5)
    fields["entropy"] = -np.sum(fractions * np.log(np.maximum(fractions, 1e-12)), axis=0) / np.log(8)
    fields["relief"] = base.terrain_relief(fields["elevation"])
    fields["no2_sd"] = base.terrain_relief(fields["no2"])
    fields["coast"], coast_path, coast_points = coast_distance(lat, lon)
    variables = {}
    quality = {}
    for key, label, units, family in FEATURES:
        if key not in fields:
            continue
        variables[key] = xr.DataArray(np.where(land, fields[key], np.nan).astype("float32"),
                                     dims=("lat", "lon"), attrs={"long_name": label, "units": units,
                                                                "factor_family": family})
        a = fields[key][land]
        quality[key] = {"missing_land_cells": int((~np.isfinite(a)).sum()),
                        "finite_quantiles": np.nanquantile(a, [0, .01, .5, .99, 1]).tolist()}
    for key, count in counts.items():
        variables[key + "_valid_dates"] = (("lat", "lon"), count)
        quality[key]["valid_date_quantiles"] = np.quantile(count[land], [0, .01, .5, 1]).tolist()
    variables["europe_land"] = (("lat", "lon"), land.astype("uint8"))
    output = xr.Dataset(variables, coords={"lat": lat, "lon": lon})
    output.attrs.update(test_days=len(dates), temporal_definition="Mean of available inputs at 13 UTC on the 146 independent test dates; NDVI on corresponding dates",
                        coast_definition="Nearest densified Natural Earth 1:50m marine coastline vertex on a sphere; max segment 0.01 degree (approximation within about 0.56 km)",
                        population_definition="Test-date-weighted 2023/2024 population counts divided by cell_area_km2",
                        heterogeneity_definition="3x3-cell elevation/mean-NO2 SD; normalized entropy of eight within-grid land-cover fractions")
    output.to_netcdf(OUT / "explanatory_fields.nc", encoding={name: {"zlib": True, "complevel": 4} for name in output.data_vars})
    log("Saved aligned explanatory fields and coverage diagnostics")
    return fields, quality, {"dynamic_sources": sources, "coastline": coast_path,
                             "coast_sampled_vertices": coast_points, "population_test_years": dict(zip(map(str, years), map(int, year_counts)))}


def assemble_samples(ds, fields):
    lat, lon = ds.lat.values, ds.lon.values
    land = ds.europe_land.values.astype(bool)
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    positions = np.flatnonzero(land.ravel())
    grid_xyz = base.xyz(yy[land], xx[land])
    blocks = base.block_ids(yy[land], xx[land])
    sites = base.read_nested_sites()
    names = [entry[0] for entry in FEATURES]
    fixed = {key: field[land] for key, field in fields.items()}
    matrices, targets, metadata = [], [], []
    rng = np.random.default_rng(SEED)
    for density_i, count in enumerate(ds.site_count.values.astype(int)):
        for repeat_i in range(3):
            tree = cKDTree(base.xyz(sites[repeat_i + 1][:count, 0], sites[repeat_i + 1][:count, 1]))
            chord, _ = tree.query(grid_xyz, workers=THREADS)
            distance = 6371.0088 * 2 * np.arcsin(np.clip(chord / 2, 0, 1))
            mae = ds.grid_mae.isel(density=density_i, repeat=repeat_i).values.ravel()[positions]
            pool = np.flatnonzero(np.isfinite(mae) & (mae > 0))
            chosen = rng.choice(pool, size=min(1000, len(pool)), replace=False)
            columns = [np.full(len(chosen), density_i + 1) if key == "density" else
                       np.log1p(distance[chosen]) if key == "distance" else fixed[key][chosen]
                       for key in names]
            matrices.append(np.column_stack(columns))
            targets.append(np.log(mae[chosen]))
            metadata.append(np.column_stack([positions[chosen], blocks[chosen],
                                             np.full(len(chosen), density_i + 1),
                                             np.full(len(chosen), repeat_i + 1)]))
        if (density_i + 1) % 8 == 0:
            log(f"Sampled {density_i + 1}/44 station-density levels")
    X, y, meta = np.concatenate(matrices).astype("float32"), np.concatenate(targets), np.concatenate(metadata).astype(int)
    unique = np.unique(meta[:, 1])
    test_blocks = np.random.default_rng(SEED + 1).choice(unique, size=round(len(unique) * .2), replace=False)
    heldout = np.isin(meta[:, 1], test_blocks)
    assert set(meta[~heldout, 1]).isdisjoint(set(meta[heldout, 1]))
    assert not np.isinf(X).any() and np.isfinite(y).all()
    np.savez_compressed(OUT / "analysis_samples.npz", X=X, log_mae=y, grid_index=meta[:, 0],
                        block_id=meta[:, 1], density_level=meta[:, 2], repeat=meta[:, 3],
                        heldout=heldout, feature_keys=np.array(names))
    return X, y, meta, heldout, test_blocks


def swarm_offsets(values, rng):
    bins = np.round(75 * (values - values.min()) / max(float(np.ptp(values)), 1e-9)).astype(int)
    offsets = np.zeros(len(values))
    for group in np.unique(bins):
        indices = rng.permutation(np.flatnonzero(bins == group))
        rank = np.arange(len(indices))
        offsets[indices] = ((rank + 1) // 2) * np.where(rank % 2, 1, -1)
    return offsets * .31 / max(float(np.abs(offsets).max()), 1)


def figures(X, values, importance, score):
    rng = np.random.default_rng(SEED + 2)
    shown = rng.choice(len(X), size=min(7000, len(X)), replace=False)
    order = np.argsort(importance[:N_MAIN])[::-1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (bar, swarm) = plt.subplots(1, 2, figsize=(14.5, 8.5), sharey=True,
                                    gridspec_kw={"width_ratios": [1, 2], "wspace": .12})
    for rank, index in enumerate(order):
        position = N_MAIN - 1 - rank
        bar.barh(position, importance[index], height=.62, color="#69a9b6")
        bar.text(importance[index] + importance[:N_MAIN].max() * .025, position,
                 f"{importance[index]:.3f}", va="center", fontsize=8, color="#3d515b")
        raw = X[shown, index]
        finite = np.isfinite(raw)
        low, high = np.nanquantile(X[:, index], [.02, .98])
        colours = np.clip((raw - low) / max(high - low, 1e-12), 0, 1)
        y = position + swarm_offsets(values[shown, index], rng)
        swarm.scatter(values[shown, index][finite], y[finite], c=colours[finite], cmap=COLORS,
                      vmin=0, vmax=1, s=7, alpha=.62, linewidths=0, rasterized=True)
        if (~finite).any():
            swarm.scatter(values[shown, index][~finite], y[~finite], c="#999999", s=7, alpha=.6, linewidths=0, rasterized=True)
    bar.set_yticks(np.arange(N_MAIN), [FEATURES[i][1] for i in order[::-1]])
    bar.set_xlim(0, importance[:N_MAIN].max() * 1.27)
    bar.set_xlabel("Mean absolute SHAP value")
    bar.set_title("Contribution magnitude", fontsize=11, loc="left")
    bar.grid(axis="x", alpha=.15)
    swarm.axvline(0, color="#7c8a91", linewidth=.8, linestyle="--")
    swarm.set_xlabel("SHAP value: contribution to predicted log(MAE)")
    swarm.set_title("Direction and distribution", fontsize=11, loc="left")
    swarm.grid(axis="x", alpha=.15)
    colourbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=COLORS),
                            ax=swarm, pad=.025, fraction=.035, aspect=35)
    colourbar.set_ticks([0, 1], labels=["Low", "High"])
    colourbar.set_label("Feature value")
    fig.suptitle("Environmental associations with ozone reconstruction error", fontsize=16, x=.57, y=.975)
    fig.text(.57, .932, f"2-degree spatial-block holdout | 132 network scenarios | held-out $R^2$ = {score:.3f}", ha="center", color="#5b6a72")
    fig.text(.27, .042, "Controls included: station density, nearest-station distance, total O3 column. Grey dots: unavailable feature.", fontsize=8, color="#5b6a72")
    fig.text(.27, .022, "Positive SHAP raises predicted error. SHAP explains associations in the fitted model, not causal effects.", fontsize=8, color="#5b6a72")
    fig.subplots_adjust(left=.255, right=.945, top=.865, bottom=.12)
    fig.savefig(OUT / "ozone_error_shap_summary.pdf", dpi=300)
    fig.savefig(OUT / "ozone_error_shap_summary.png", dpi=300)
    plt.close(fig)
    with PdfPages(OUT / "ozone_error_shap_dependence.pdf") as pdf:
        for page, first in enumerate(range(0, N_MAIN, 8), 1):
            page_order = list(order[first:first + 8])
            nrows = (len(page_order) + 1) // 2
            fig, axes = plt.subplots(nrows, 2, figsize=(12.8, 3 * nrows))
            for axis, index in zip(axes.ravel(), page_order + [None] * 8):
                if index is None:
                    axis.set_visible(False)
                    continue
                key = FEATURES[index][0]
                unit = FEATURES[index][2]
                scale = 1e-6 if key == "radiation" else 1.0
                x, s = X[:, index] * scale, values[:, index]
                if key == "radiation":
                    unit = r"MJ m$^{-2}$"
                elif key == "population":
                    unit = r"persons km$^{-2}$"
                elif key in {"forest", "cropland", "urban"}:
                    unit = "Cover fraction (0-1)"
                elif key == "ndvi":
                    unit = "NDVI (unitless)"
                elif key == "entropy":
                    unit = "Normalized entropy (0-1)"
                valid = np.isfinite(x)
                points = shown[np.isfinite(X[shown, index])]
                axis.scatter(x[points], values[points, index], s=7, alpha=.38,
                             color="#429bb0", linewidths=0, rasterized=True)
                edges = np.unique(np.quantile(x[valid], np.linspace(0, 1, 11)))
                groups = np.digitize(x[valid], edges[1:-1])
                medians = [(np.median(x[valid][groups == group]), np.median(s[valid][groups == group]))
                           for group in np.unique(groups)]
                axis.plot(*np.asarray(medians).T, color="#d37358", linewidth=1.6, marker="o", markersize=2.5)
                axis.axhline(0, color="#89959b", linewidth=.6, linestyle="--")
                axis.set_title(FEATURES[index][1], fontsize=10, loc="left")
                axis.set_xlabel(unit, fontsize=9)
                axis.set_ylabel("SHAP for log(MAE)", fontsize=9)
                axis.tick_params(labelsize=8)
                axis.grid(alpha=.12)
            fig.suptitle(f"Ozone error: SHAP dependence on held-out spatial blocks ({page}/2)", fontsize=14)
            fig.text(.5, .014, "Points: held-out samples. Coral line: median in feature-quantile bins; not a causal response curve.", ha="center", fontsize=8)
            fig.tight_layout(rect=(0, .035, 1, .96), h_pad=2)
            pdf.savefig(fig, dpi=300)
            fig.savefig(OUT / f"ozone_error_shap_dependence_{page}.png", dpi=250)
            plt.close(fig)


def main():
    log("Building extended error-SHAP analysis; existing inputs are read-only")
    dates = base.read_test_dates()
    with xr.open_dataset(base.GRID_MAE_PATH) as ds:
        ds = ds.load()
    assert ds.sizes["density"] == 44 and ds.sizes["repeat"] == 3
    fields, quality, provenance = build_fields(ds, dates)
    X, y, meta, test, test_blocks = assemble_samples(ds, fields)
    log(f"Training XGBoost: {int((~test).sum())} train, {int(test.sum())} spatial holdout, {X.shape[1]} features")
    model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=500, max_depth=5,
                            learning_rate=.04, min_child_weight=10, subsample=.8,
                            colsample_bytree=.9, reg_lambda=5, tree_method="hist",
                            n_jobs=THREADS, random_state=SEED)
    model.fit(X[~test], y[~test], verbose=False)
    model.save_model(OUT / "mae_driver_extended_xgboost.json")
    booster = model.get_booster()
    data = xgb.DMatrix(X[test])
    predicted = booster.predict(data)
    contributions = booster.predict(data, pred_contribs=True, approx_contribs=False)
    np.testing.assert_allclose(contributions.sum(axis=1), predicted, atol=2e-5, rtol=2e-5)
    shap_values = contributions[:, :-1]
    assert np.isfinite(shap_values).all()
    error = y[test] - predicted
    score = float(1 - np.sum(error ** 2) / np.sum((y[test] - y[test].mean()) ** 2))
    importance = np.abs(shap_values).mean(axis=0)
    rows = [{"feature": label, "key": key, "family": family, "unit": unit,
             "is_control": i >= N_MAIN, "mean_abs_shap_log_mae": float(importance[i]),
             "share_of_all_feature_importance_percent": float(100 * importance[i] / importance.sum()),
             "missing_holdout_percent": float(100 * np.isnan(X[test, i]).mean())}
            for i, (key, label, unit, family) in enumerate(FEATURES)]
    csv_write(OUT / "feature_importance.csv", sorted(rows, key=lambda row: row["mean_abs_shap_log_mae"], reverse=True))
    np.savez_compressed(OUT / "heldout_shap_values.npz", X=X[test], shap_values=shap_values,
                        base_values=contributions[:, -1], prediction_log_mae=predicted,
                        observed_log_mae=y[test], metadata=meta[test], feature_keys=np.array([f[0] for f in FEATURES]))
    metrics = {"target": "log(independent-test grid-cell MAE in ug m-3)", "reference": "CAMS surface ozone at 0 m AGL",
               "train_samples": int((~test).sum()), "heldout_samples": int(test.sum()),
               "spatial_holdout_r2_log_mae": score, "spatial_holdout_rmse_log_mae": float(np.sqrt(np.mean(error ** 2))),
               "heldout_blocks": list(map(int, sorted(test_blocks))), "spatial_block_degrees": 2,
               "same_grid_never_in_both_splits": True,
               "max_shap_additivity_error": float(np.max(np.abs(contributions.sum(axis=1) - predicted))),
               "model_parameters": model.get_params(), "data_quality": quality,
               "features": rows, "test_dates": list(map(str, dates)), "provenance": provenance,
               "interpretation": "Associations with reconstruction MAE against CAMS, not causal effects or independent station-observation validation. Native tree-path-dependent TreeSHAP; correlated variables can share attribution. Missing predictors are handled natively, not filled with zeros."}
    (OUT / "analysis_summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log(f"Spatial holdout R2={score:.4f}; TreeSHAP additivity verified")
    figures(X[test], shap_values, importance, score)
    (OUT / "README.md").write_text(
        "# Extended ozone-error SHAP analysis\n\n"
        "Run: xgboostTrain/.venv/bin/python analyze_extended_shap.py\n\n"
        "All 44 density levels and 3 network repeats are represented by 1,000 independently sampled grid cells each. "
        "This uses all error levels, not only the upper-error tail. The response is log(MAE) over 146 independent test dates. "
        "20% of 2-degree spatial blocks are held out jointly across all network scenarios.\n\n"
        "NO2/HCHO/CO and the background O3 control are CAMS total columns in DU, not emissions or surface concentrations. "
        "Radiation is ERA5 clear-sky ssrdc in J m-2 at the cached daily 13 UTC timestamps; dependence axes show MJ m-2. "
        "Population density uses test-year-weighted population / actual grid area. NDVI uses available values on the same test dates. "
        "Land-cover diversity is normalized entropy of the eight fractions; local relief and NO2 variability are 3x3-cell spatial SDs. "
        "Coast distance uses the physical marine coastline, not international borders.\n\n"
        "Main figures show 14 requested environmental factors. Three controls remain in the fitted model and full importance table. "
        "Dependence curves are binned associations. Feature colors in the summary use heldout 2nd-98th percentiles for display only. "
        "Model, samples, SHAP arrays, aligned fields, date coverage and exact metrics are saved alongside the figures.\n")
    log("COMPLETE: two publication PDFs, three PNG previews and reproducible analysis results")


if __name__ == "__main__":
    main()
