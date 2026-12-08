#!/usr/bin/env python3
"""Assess the observed European O3 monitoring network against required density."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parents[2]
SITE_DIR = CODE_DIR / "siteDensitySimulation"
if str(SITE_DIR) not in sys.path:
    sys.path.insert(0, str(SITE_DIR))

from land_mask import _natural_earth_geometry, geometry_mask  # noqa: E402
from map_required_density import atomic_json, atomic_netcdf  # noqa: E402

MONITOR_PATH = HERE.parents[3] / "data/monitorSite/EU_monitor_hourly_O3_combined.nc"
REQUIRED_PATH = HERE / "required_site_density.nc"
SITE_CSV = HERE / "actual_monitor_sites_2023_2024.csv"
ACTUAL_NC = HERE / "actual_site_density_100km.nc"
ASSESSMENT_NC = HERE / "actual_network_assessment.nc"
SUMMARY_JSON = HERE / "actual_network_assessment_summary.json"
SUMMARY_CSV = HERE / "actual_network_assessment.csv"
RESULTS_MD = HERE / "ACTUAL_NETWORK_RESULTS.md"
RADIUS_KM = 100.0
EARTH_RADIUS_KM = 6371.0088
PERIOD_START = np.datetime64("2023-01-01T00:00:00")
PERIOD_END = np.datetime64("2025-01-01T00:00:00")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def parse_numeric(values: np.ndarray, name: str) -> np.ndarray:
    output = np.full(np.asarray(values).size, np.nan, dtype=np.float64)
    for index, value in enumerate(np.asarray(values).astype(str)):
        try:
            output[index] = float(value.strip().replace(",", "."))
        except ValueError:
            pass
    if not np.isfinite(output).all():
        bad = np.flatnonzero(~np.isfinite(output))
        raise ValueError(f"{name} contains {bad.size} invalid values; first indices={bad[:10].tolist()}")
    return output


def validate_monitor_schema(ds: xr.Dataset) -> None:
    required = {"time", "station", "O3", "station_code", "longitude", "latitude"}
    missing = required - set(ds.variables)
    if missing:
        raise ValueError(f"Monitor file is missing variables: {sorted(missing)}")
    if ds.O3.dims != ("station", "time"):
        raise ValueError(f"O3 must have dimensions ('station', 'time'), found {ds.O3.dims}")
    if any(ds[name].dims != ("station",) for name in ("station_code", "longitude", "latitude")):
        raise ValueError("Station metadata must be one-dimensional over station")


def valid_observation_summary(o3: xr.DataArray, time_indices: np.ndarray, chunk_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stations = o3.sizes["station"]
    counts = np.zeros(stations, dtype=np.int64)
    first = np.full(stations, -1, dtype=np.int32)
    last = np.full(stations, -1, dtype=np.int32)
    for start in range(0, stations, chunk_size):
        stop = min(start + chunk_size, stations)
        values = np.asarray(o3.isel(station=slice(start, stop), time=time_indices).values)
        valid = np.isfinite(values)
        chunk_counts = valid.sum(axis=1, dtype=np.int64)
        counts[start:stop] = chunk_counts
        for local in np.flatnonzero(chunk_counts):
            positions = np.flatnonzero(valid[local])
            first[start + local] = int(positions[0])
            last[start + local] = int(positions[-1])
    return counts, first, last


def geometry_contains(geometry, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    try:
        from shapely import intersects_xy
        return np.asarray(intersects_xy(geometry, lon, lat), dtype=bool)
    except ImportError:
        from shapely.geometry import Point
        from shapely.prepared import prep
        prepared = prep(geometry)
        return np.array([prepared.intersects(Point(x, y)) for x, y in zip(lon, lat)], dtype=bool)


def european_country_geometries() -> tuple[dict[str, object], dict[str, str], Path]:
    """Return Natural Earth geographic-Europe country polygons grouped by ADM0_A3."""
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.ops import unary_union
    except Exception as exc:
        raise RuntimeError("Cartopy and Shapely are required for country-level assessment masks") from exc
    _, source, _ = _natural_earth_geometry()
    grouped: dict[str, list[object]] = {}
    source_country_codes: dict[str, str] = {}
    for record in shpreader.Reader(source).records():
        if record.attributes.get("CONTINENT") != "Europe":
            continue
        code = record.attributes.get("ADM0_A3")
        if not code:
            raise RuntimeError("Natural Earth European record lacks ADM0_A3")
        grouped.setdefault(code, []).append(record.geometry)
        iso_a2 = record.attributes.get("ISO_A2")
        if iso_a2 and iso_a2 != "-99":
            source_country_codes[iso_a2] = code
        # Natural Earth 110m uses -99 for a few well-known European ISO-2
        # codes; the monitor file uses those ISO-2 codes.
        name = record.attributes.get("NAME")
        if name == "Norway":
            source_country_codes["NO"] = code
        elif name == "France":
            source_country_codes["FR"] = code
        elif name == "United Kingdom":
            source_country_codes["GB"] = code
        elif name == "Kosovo":
            source_country_codes["XK"] = code
    if not grouped:
        raise RuntimeError("Natural Earth returned no geographic-Europe country polygons")
    return ({code: unary_union(geometries) for code, geometries in grouped.items()},
            source_country_codes, Path(source))


def assign_european_countries(lon: np.ndarray, lat: np.ndarray,
                              country_geometries: dict[str, object],
                              reported_country_codes: np.ndarray | None = None,
                              source_country_codes: dict[str, str] | None = None) -> np.ndarray:
    """Assign each coordinate to one geographic-Europe Natural Earth country."""
    assigned = np.full(lon.size, "", dtype="U3")
    for code, geometry in country_geometries.items():
        hits = geometry_contains(geometry, lon, lat)
        collision = hits & (assigned != "") & (assigned != code)
        if np.any(collision):
            raise ValueError(f"Station coordinates ambiguously match multiple countries: {np.flatnonzero(collision)[:10].tolist()}")
        assigned[hits] = code
    if reported_country_codes is not None:
        if source_country_codes is None:
            raise ValueError("source_country_codes are required with reported_country_codes")
        for index, country_code in enumerate(np.asarray(reported_country_codes).astype(str)):
            mapped = source_country_codes.get(country_code)
            if mapped:
                assigned[index] = mapped
    return assigned


def extract_sites(path: Path, target_lat: np.ndarray, target_lon: np.ndarray) -> tuple[list[dict], dict, object]:
    with xr.open_dataset(path) as ds:
        validate_monitor_schema(ds)
        times = np.asarray(ds.time.values)
        time_indices = np.flatnonzero((times >= PERIOD_START) & (times < PERIOD_END))
        if time_indices.size != 17544:
            raise ValueError(f"Expected all 17,544 hours in 2023-2024, found {time_indices.size}")
        ids = np.asarray(ds.station.values).astype(str)
        codes = np.asarray(ds.station_code.values).astype(str)
        if not np.array_equal(ids, codes):
            raise ValueError("station coordinate and station_code differ")
        unique, multiplicity = np.unique(ids, return_counts=True)
        duplicates = unique[multiplicity > 1]
        if duplicates.size:
            raise ValueError(f"Duplicate station IDs are ambiguous: {duplicates[:10].tolist()}")
        lon = parse_numeric(ds.longitude.values, "longitude")
        lat = parse_numeric(ds.latitude.values, "latitude")
        if np.any((lon < -180) | (lon > 180) | (lat < -90) | (lat > 90)):
            raise ValueError("Station coordinates fall outside valid longitude/latitude ranges")
        counts, first, last = valid_observation_summary(ds.O3, time_indices)
        names = np.asarray(ds.get("station_name", xr.DataArray(np.full(ids.size, ""), dims="station")).values).astype(str)
        countries = np.asarray(ds.get("country_code", xr.DataArray(np.full(ids.size, ""), dims="station")).values).astype(str)

    has_o3 = counts > 0
    country_geometries, source_country_codes, geometry_source = european_country_geometries()
    natural_earth_country = assign_european_countries(
        lon, lat, country_geometries, countries, source_country_codes
    )
    in_europe = natural_earth_country != ""
    half_lat = abs(float(target_lat[1] - target_lat[0])) / 2
    half_lon = abs(float(target_lon[1] - target_lon[0])) / 2
    in_grid = ((lat >= target_lat[0] - half_lat) & (lat <= target_lat[-1] + half_lat) &
               (lon >= target_lon[0] - half_lon) & (lon <= target_lon[-1] + half_lon))
    included = has_o3 & in_europe & in_grid
    included_country_codes = sorted(set(natural_earth_country[included]))
    if not included_country_codes:
        raise RuntimeError("No valid 2023–2024 O3 station falls in a European country grid cell")
    try:
        from shapely.ops import unary_union
    except Exception as exc:
        raise RuntimeError("Shapely is required for the assessment mask") from exc
    assessment_geometry = unary_union([country_geometries[code] for code in included_country_codes])
    selected = []
    selected_indices = np.flatnonzero(included)
    period_times = times[time_indices]
    for index in selected_indices:
        selected.append({
            "station_id": ids[index], "station_name": names[index], "country_code": countries[index],
            "natural_earth_country_a3": natural_earth_country[index],
            "longitude": float(lon[index]), "latitude": float(lat[index]),
            "valid_o3_observations_2023_2024": int(counts[index]),
            "first_valid_o3": str(period_times[first[index]]), "last_valid_o3": str(period_times[last[index]]),
        })
    qa = {
        "source": str(path), "source_sha256": sha256_file(path),
        "source_stations": int(ids.size), "unique_station_ids": int(np.unique(ids).size),
        "period_start_inclusive": str(PERIOD_START), "period_end_exclusive": str(PERIOD_END),
        "period_hours": int(time_indices.size), "stations_with_valid_o3": int(has_o3.sum()),
        "stations_in_natural_earth_europe": int((has_o3 & in_europe).sum()),
        "included_stations": int(included.sum()),
        "excluded_no_valid_o3": int((~has_o3).sum()),
        "excluded_outside_europe_or_grid": int((has_o3 & ~included).sum()),
        "included_valid_observations": int(counts[included].sum()),
        "natural_earth_source": str(geometry_source),
        "assessment_domain_definition": "Natural Earth geographic-Europe country land containing >=1 unique station with >=1 finite O3 observation in 2023-2024",
        "included_natural_earth_countries": included_country_codes,
        "included_country_station_counts": {
            code: int((natural_earth_country[included] == code).sum()) for code in included_country_codes
        },
        "longitude_range": [float(lon[included].min()), float(lon[included].max())],
        "latitude_range": [float(lat[included].min()), float(lat[included].max())],
    }
    return selected, qa, assessment_geometry


def local_station_counts(grid_lat: np.ndarray, grid_lon: np.ndarray, land: np.ndarray,
                         site_lat: np.ndarray, site_lon: np.ndarray,
                         radius_km: float = RADIUS_KM) -> np.ndarray:
    from sklearn.neighbors import BallTree
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    if site_lat.size == 0 or site_lat.shape != site_lon.shape:
        raise ValueError("At least one paired station coordinate is required")
    y, x = np.meshgrid(grid_lat, grid_lon, indexing="ij")
    queries = np.deg2rad(np.column_stack((y[land], x[land])))
    sites = np.deg2rad(np.column_stack((site_lat, site_lon)))
    tree = BallTree(sites, metric="haversine")
    values = tree.query_radius(queries, r=radius_km / EARTH_RADIUS_KM, count_only=True)
    output = np.zeros(land.shape, dtype=np.uint16)
    output[land] = values.astype(np.uint16)
    return output


def classify_network(actual: np.ndarray, required: np.ndarray, land: np.ndarray,
                     unreachable: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=np.float64)
    required = np.asarray(required, dtype=np.float64)
    land = np.asarray(land, dtype=bool)
    unreachable = np.asarray(unreachable, dtype=bool)
    if not (actual.shape == required.shape == land.shape == unreachable.shape):
        raise ValueError("Assessment arrays must have identical shapes")
    if np.any(land & (~np.isfinite(actual) | ~np.isfinite(required) | (required <= 0))):
        raise ValueError("Every European land cell must have finite positive assessment inputs")
    if np.any(unreachable & ~land):
        raise ValueError("Unreachable cells must be European land")

    reachable = land & ~unreachable
    ratio = np.full(actual.shape, np.nan, dtype=np.float64)
    ratio[reachable] = actual[reachable] / required[reachable]
    status = np.zeros(actual.shape, dtype=np.uint8)
    status[reachable & (ratio >= 1.0)] = 1
    status[reachable & (ratio < 1.0)] = 2
    status[unreachable] = 3
    ratio_class = np.zeros(actual.shape, dtype=np.uint8)
    ratio_class[reachable & (ratio >= 1.0)] = 1
    ratio_class[reachable & (ratio >= 0.8) & (ratio < 1.0)] = 2
    ratio_class[reachable & (ratio >= 0.5) & (ratio < 0.8)] = 3
    ratio_class[reachable & (ratio < 0.5)] = 4
    ratio_class[unreachable] = 5
    if not (np.all(status[land] > 0) and np.all(ratio_class[land] > 0)):
        raise RuntimeError("Classification is not exhaustive")
    return ratio, status, ratio_class


def category_statistics(classes: np.ndarray, land: np.ndarray, area: np.ndarray,
                        labels: dict[int, str]) -> list[dict]:
    denominator_cells = int(land.sum())
    denominator_area = float(area[land].sum())
    rows = []
    for code, label in labels.items():
        selected = land & (classes == code)
        cell_count = int(selected.sum())
        area_km2 = float(area[selected].sum())
        rows.append({"code": code, "category": label, "cells": cell_count,
                     "cell_fraction": cell_count / denominator_cells,
                     "area_km2": area_km2, "area_fraction": area_km2 / denominator_area})
    if not np.isclose(sum(row["cell_fraction"] for row in rows), 1.0, atol=1e-12):
        raise RuntimeError("Category cell fractions do not sum to one")
    if not np.isclose(sum(row["area_fraction"] for row in rows), 1.0, atol=1e-12):
        raise RuntimeError("Category area fractions do not sum to one")
    return rows


def _base_map(title: str, lat: np.ndarray, lon: np.ndarray):
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12.5, 8.2), subplot_kw={"projection": projection})
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.45, edgecolor="0.25")
    ax.coastlines(resolution="110m", linewidth=0.65)
    ax.set_extent([float(lon.min()) - 0.05, float(lon.max()) + 0.05,
                   float(lat.min()) - 0.05, float(lat.max()) + 0.05], crs=projection)
    lines = ax.gridlines(draw_labels=True, linewidth=0.25, color="0.5", alpha=0.5, linestyle=":")
    lines.top_labels = False; lines.right_labels = False
    ax.set_title(title, fontsize=14, pad=12)
    return fig, ax, projection


def save_figure(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_actual(ds: xr.Dataset, sites: list[dict]) -> None:
    import matplotlib.pyplot as plt
    field = np.asarray(ds.actual_site_density.values)
    finite = field[np.isfinite(field)]
    vmax = float(np.quantile(finite, 0.99))
    if vmax <= 0:
        vmax = 1.0
    fig, ax, projection = _base_map("Observed O₃ monitoring-site density in countries with valid stations", ds.lat.values, ds.lon.values)
    mesh = ax.pcolormesh(ds.lon, ds.lat, field, cmap="YlGnBu", vmin=0, vmax=vmax,
                         shading="auto", transform=projection)
    ax.scatter([site["longitude"] for site in sites], [site["latitude"] for site in sites],
               s=2.0, c="black", alpha=0.45, linewidths=0, transform=projection, zorder=3)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.025, shrink=0.88, extend="max")
    colorbar.set_label("Observed sites per 10,000 km²\n(100 km circular neighborhood)")
    fig.text(0.5, 0.035, f"{len(sites):,} unique stations with ≥1 valid O₃ observation in 2023–2024; only countries containing these stations are assessed; black dots show locations.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.91, top=0.91, bottom=0.11)
    save_figure(fig, HERE / "actual_site_density_100km_europe")


def plot_discrete(ds: xr.Dataset, variable: str, title: str, colors: list[str],
                  legend_labels: list[str], stem: str, note: str) -> None:
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    values = np.asarray(ds[variable].values)
    field = np.ma.masked_where(values == 0, values)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(0.5, len(colors) + 1.5), cmap.N)
    fig, ax, projection = _base_map(title, ds.lat.values, ds.lon.values)
    ax.pcolormesh(ds.lon, ds.lat, field, cmap=cmap, norm=norm, shading="auto", transform=projection)
    handles = [Patch(facecolor=color, edgecolor="0.3", label=label) for color, label in zip(colors, legend_labels)]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.95, fontsize=9)
    fig.text(0.5, 0.035, note, ha="center", fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.11)
    save_figure(fig, HERE / stem)


def write_report(summary: dict) -> None:
    def table(rows: list[dict]) -> str:
        lines = ["| 类别 | 格点数 | 格点占比 | 面积占比 |", "|---|---:|---:|---:|"]
        lines.extend(f"| {row['category']} | {row['cells']:,} | {row['cell_fraction']:.2%} | {row['area_fraction']:.2%} |" for row in rows)
        return "\n".join(lines)
    ratio_rows = summary["coverage_ratio_categories"]
    severe = summary["severe_shortfall_total"]
    text = f"""# 欧洲真实站网覆盖评估

## 数据与方法

- 源文件：`data/monitorSite/EU_monitor_hourly_O3_combined.nc`。
- 2023–2024年中至少有一次有效O₃观测的源站：{summary['station_qa']['stations_with_valid_o3']:,}；位于目标欧洲陆地域的最终唯一站：**{summary['station_qa']['included_stations']:,}**。
- 评估域为至少包含一个上述有效站的 Natural Earth 欧洲国家陆地（`ADM0_A3`：{', '.join(summary['station_qa']['included_natural_earth_countries'])}），共 {summary['assessment_land_cells']:,} 个0.1°格点、{summary['assessment_land_area_km2']:,.0f} km²；没有有效站的欧洲国家陆地、海洋及非欧洲陆地均保持白色且不参与统计。
- 每个评估域0.1°陆地格点中心统计100 km内站点数，采用完整圆面积换算：$D_{{actual}}=N_{{100km}}/\\pi$ 站/10,000 km²。
- 可达需求格点计算 $R=D_{{actual}}/D_{{req}}$；实验范围内不可达格点不伪造R值，单独列为“不可达严重不足”。
- 海岸邻域的分母仍为完整100 km圆面积，因此本指标表示邻域站网强度，不是行政区内部密度。

## 现有站网是否满足要求

{table(summary['requirement_status_categories'])}

## 站点密度满足比例

{table(ratio_rows)}

- 严重不足合计（可达 $R<0.5$ + 不可达）：**{severe['cells']:,} 格点，格点占比 {severe['cell_fraction']:.2%}，面积占比 {severe['area_fraction']:.2%}**。

## 输出

- `actual_site_density_100km_europe.png/.pdf`：真实站点密度。
- `actual_network_requirement_status_europe.png/.pdf`：已满足、可达未满足、不可达未满足。
- `actual_network_coverage_ratio_europe.png/.pdf`：R等级与两类严重不足。
- `actual_site_density_100km.nc`、`actual_network_assessment.nc`：完整数值结果。
- `actual_network_assessment_summary.json/.csv`：格点与面积加权比例。
"""
    RESULTS_MD.write_text(text, encoding="utf-8")


def run() -> dict:
    with xr.open_dataset(REQUIRED_PATH) as required_source:
        required_ds = required_source.load()
    lat = np.asarray(required_ds.lat.values, dtype=np.float64)
    lon = np.asarray(required_ds.lon.values, dtype=np.float64)
    land = np.asarray(required_ds.europe_land.values, dtype=bool)
    area = np.asarray(required_ds.cell_area_km2.values, dtype=np.float64)
    required = np.asarray(required_ds.required_site_density.values, dtype=np.float64)
    unreachable = np.asarray(required_ds.unreachable_within_tested_range.values, dtype=bool)
    if land.shape != (420, 700) or not (np.allclose(np.diff(lat), 0.1) and np.allclose(np.diff(lon), 0.1)):
        raise ValueError("Required-density grid is not the formal 420x700 0.1-degree grid")
    if np.any(land & (~np.isfinite(required) | ~np.isfinite(area))):
        raise ValueError("Required-density input is incomplete over European land")

    sites, station_qa, assessment_geometry = extract_sites(MONITOR_PATH, lat, lon)
    assessment_land = land & geometry_mask(assessment_geometry, lat, lon)
    if not assessment_land.any():
        raise RuntimeError("Country-level assessment land mask is empty")
    if np.any(assessment_land & (~np.isfinite(required) | ~np.isfinite(area))):
        raise ValueError("Required-density input is incomplete over the monitor-covered country land")
    station_qa["assessment_land_cells"] = int(assessment_land.sum())
    station_qa["assessment_land_area_km2"] = float(area[assessment_land].sum())
    atomic_csv(SITE_CSV, sites, ["station_id", "station_name", "country_code", "longitude", "latitude",
                                    "natural_earth_country_a3", "valid_o3_observations_2023_2024",
                                    "first_valid_o3", "last_valid_o3"])
    site_lat = np.array([site["latitude"] for site in sites])
    site_lon = np.array([site["longitude"] for site in sites])
    counts = local_station_counts(lat, lon, assessment_land, site_lat, site_lon)
    density = np.full(land.shape, np.nan, dtype=np.float64)
    density[assessment_land] = counts[assessment_land] * 10000.0 / (np.pi * RADIUS_KM ** 2)
    if not np.allclose(density[assessment_land], counts[assessment_land] / np.pi, rtol=0, atol=1e-7):
        raise RuntimeError("100 km density conversion failed")
    created = datetime.now(timezone.utc).isoformat()
    actual_ds = xr.Dataset(
        {"actual_site_density": (("lat", "lon"), density.astype(np.float32)),
         "stations_within_100km": (("lat", "lon"), counts),
         "europe_land": (("lat", "lon"), land.astype(np.uint8)),
         "assessment_land": (("lat", "lon"), assessment_land.astype(np.uint8)),
         "cell_area_km2": (("lat", "lon"), area.astype(np.float32))},
        coords={"lat": lat, "lon": lon},
        attrs={"title": "Observed European O3 monitoring-site density", "radius_km": RADIUS_KM,
               "density_denominator": "full pi * radius^2 circle; not clipped at coast or borders",
               "station_period": "2023-01-01 inclusive to 2025-01-01 exclusive; at least one finite O3 observation",
               "assessment_domain": station_qa["assessment_domain_definition"],
               "assessment_countries_adm0_a3": ",".join(station_qa["included_natural_earth_countries"]),
               "unique_stations": len(sites), "monitor_source_sha256": station_qa["source_sha256"],
               "required_density_contract_sha256": required_ds.attrs.get("contract_sha256", ""), "created_utc": created})
    actual_ds.actual_site_density.attrs["units"] = "sites per 10,000 km2"
    actual_ds.stations_within_100km.attrs["units"] = "sites"
    actual_ds.cell_area_km2.attrs["units"] = "km2"
    atomic_netcdf(actual_ds, ACTUAL_NC)

    ratio, status, ratio_class = classify_network(density, required, assessment_land, unreachable & assessment_land)
    required_for_assessment = np.where(assessment_land, required, np.nan)
    unreachable_for_assessment = unreachable & assessment_land
    assessment_ds = xr.Dataset(
        {"actual_site_density": (("lat", "lon"), density.astype(np.float32)),
         "required_site_density": (("lat", "lon"), required_for_assessment.astype(np.float32)),
         "coverage_ratio": (("lat", "lon"), ratio.astype(np.float32)),
         "requirement_status": (("lat", "lon"), status),
         "coverage_ratio_class": (("lat", "lon"), ratio_class),
         "unreachable_within_tested_range": (("lat", "lon"), unreachable_for_assessment.astype(np.uint8)),
         "europe_land": (("lat", "lon"), land.astype(np.uint8)),
         "assessment_land": (("lat", "lon"), assessment_land.astype(np.uint8)),
         "cell_area_km2": (("lat", "lon"), area.astype(np.float32))},
        coords={"lat": lat, "lon": lon},
        attrs={"title": "Observed O3 network coverage relative to required site density",
               "coverage_ratio_definition": "actual_site_density / required_site_density for reachable requirement cells only",
               "unreachable_handling": "ratio is NaN; classified separately as unreachable severe shortfall",
               "assessment_domain": station_qa["assessment_domain_definition"],
               "assessment_countries_adm0_a3": ",".join(station_qa["included_natural_earth_countries"]),
               "radius_km": RADIUS_KM, "monitor_source_sha256": station_qa["source_sha256"],
               "required_density_contract_sha256": required_ds.attrs.get("contract_sha256", ""), "created_utc": created})
    for name in ("actual_site_density", "required_site_density"):
        assessment_ds[name].attrs["units"] = "sites per 10,000 km2"
    assessment_ds.coverage_ratio.attrs["units"] = "1"
    assessment_ds.requirement_status.attrs.update(flag_values=np.array([0, 1, 2, 3], dtype=np.uint8),
                                                                                                    flag_meanings="outside_assessment_domain satisfied reachable_not_satisfied unreachable_not_satisfied")
    assessment_ds.coverage_ratio_class.attrs.update(flag_values=np.arange(6, dtype=np.uint8),
                                                                                                        flag_meanings="outside_assessment_domain satisfied near_satisfied insufficient reachable_severe_shortfall unreachable_severe_shortfall")
    atomic_netcdf(assessment_ds, ASSESSMENT_NC)

    status_labels = {1: "已满足", 2: "可达但未满足", 3: "不可达且未满足"}
    ratio_labels = {1: "已满足 (R≥1)", 2: "接近满足 (0.8≤R<1)", 3: "不足 (0.5≤R<0.8)",
                    4: "可达严重不足 (R<0.5)", 5: "不可达严重不足"}
    status_rows = category_statistics(status, assessment_land, area, status_labels)
    ratio_rows = category_statistics(ratio_class, assessment_land, area, ratio_labels)
    severe_rows = [row for row in ratio_rows if row["code"] in (4, 5)]
    severe = {"category": "严重不足合计", "cells": sum(row["cells"] for row in severe_rows),
              "cell_fraction": sum(row["cell_fraction"] for row in severe_rows),
              "area_km2": sum(row["area_km2"] for row in severe_rows),
              "area_fraction": sum(row["area_fraction"] for row in severe_rows)}
    summary = {"method": {"radius_km": RADIUS_KM, "density_formula": "N_within_100km / pi",
                           "station_filter": "at least one finite O3 observation during 2023-2024"},
               "station_qa": station_qa, "europe_land_cells": int(land.sum()),
               "europe_land_area_km2": float(area[land].sum()),
               "assessment_land_cells": int(assessment_land.sum()),
               "assessment_land_area_km2": float(area[assessment_land].sum()),
               "actual_density": {"zero_density_cells": int((assessment_land & (density == 0)).sum()),
                                  "maximum_sites_within_100km": int(counts[assessment_land].max()),
                                  "maximum_density": float(density[assessment_land].max()),
                                  "mean_density": float(density[assessment_land].mean())},
               "requirement_status_categories": status_rows,
               "coverage_ratio_categories": ratio_rows, "severe_shortfall_total": severe,
               "outputs": {"site_csv": str(SITE_CSV), "actual_density_netcdf": str(ACTUAL_NC),
                           "assessment_netcdf": str(ASSESSMENT_NC)}}
    atomic_json(SUMMARY_JSON, summary)
    csv_rows = ([{"map": "requirement_status", **row} for row in status_rows] +
                [{"map": "coverage_ratio", **row} for row in ratio_rows] +
                [{"map": "coverage_ratio", "code": "4+5", **severe}])
    atomic_csv(SUMMARY_CSV, csv_rows, ["map", "code", "category", "cells", "cell_fraction", "area_km2", "area_fraction"])
    write_report(summary)

    plot_actual(actual_ds, sites)
    plot_discrete(assessment_ds, "requirement_status", "Does the observed O₃ monitoring network meet the required density?",
                  ["#2ca25f", "#ef3b2c", "#67000d"],
                  ["Satisfied", "Not satisfied (reachable requirement)", "Not satisfied (requirement unreachable in experiment)"],
                  "actual_network_requirement_status_europe",
                  "Only countries containing valid 2023–2024 O₃ stations are assessed; observed density uses a 100 km neighborhood; unreachable requirements are conservatively not satisfied.")
    plot_discrete(assessment_ds, "coverage_ratio_class", "Observed-to-required O₃ monitoring-site density ratio",
                  ["#238b45", "#a1d76a", "#feb24c", "#ef3b2c", "#67000d"],
                  ["Satisfied: R ≥ 1", "Near satisfied: 0.8 ≤ R < 1", "Insufficient: 0.5 ≤ R < 0.8",
                   "Reachable severe shortfall: R < 0.5", "Unreachable severe shortfall (R undefined)"],
                  "actual_network_coverage_ratio_europe",
                  "Only countries containing valid 2023–2024 O₃ stations are assessed; R = observed / required density for reachable cells; unreachable cells are a separate severe-shortfall class.")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    summary = run()
    print(json.dumps({"included_stations": summary["station_qa"]["included_stations"],
                      "requirement_status": summary["requirement_status_categories"],
                      "coverage_ratio": summary["coverage_ratio_categories"],
                      "severe_shortfall_total": summary["severe_shortfall_total"]},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())