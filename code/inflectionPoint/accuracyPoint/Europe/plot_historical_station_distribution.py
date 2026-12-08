#!/usr/bin/env python3
"""Plot every geographically European O3 station with any historical observation."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parents[2]
SITE_DIR = CODE_DIR / "siteDensitySimulation"
if str(SITE_DIR) not in sys.path:
    sys.path.insert(0, str(SITE_DIR))

from land_mask import _natural_earth_geometry  # noqa: E402

MONITOR_PATH = HERE.parents[3] / "data/monitorSite/EU_monitor_hourly_O3_combined.nc"
OUTPUT_CSV = HERE / "historical_o3_monitor_sites_europe.csv"
OUTPUT_STEM = HERE / "historical_o3_monitor_station_distribution_europe"


def parse_numeric(values: np.ndarray, name: str) -> np.ndarray:
    output = np.full(np.asarray(values).size, np.nan, dtype=np.float64)
    for index, value in enumerate(np.asarray(values).astype(str)):
        try:
            output[index] = float(value.strip().replace(",", "."))
        except ValueError:
            pass
    if not np.isfinite(output).all():
        raise ValueError(f"{name} contains invalid coordinates")
    return output


def has_historical_observation(o3: xr.DataArray, chunk_size: int = 128) -> np.ndarray:
    result = np.zeros(o3.sizes["station"], dtype=bool)
    for start in range(0, o3.sizes["station"], chunk_size):
        stop = min(start + chunk_size, o3.sizes["station"])
        result[start:stop] = np.isfinite(o3.isel(station=slice(start, stop)).values).any(axis=1)
    return result


def geographic_europe(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, set[str]]:
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.ops import unary_union
        from shapely import intersects_xy
    except Exception as exc:
        raise RuntimeError("Cartopy and Shapely are required") from exc
    _, source, _ = _natural_earth_geometry()
    records = [record for record in shpreader.Reader(source).records()
               if record.attributes.get("CONTINENT") == "Europe"]
    polygons = [record.geometry for record in records]
    country_codes = {record.attributes.get("ISO_A2") for record in records}
    # Natural Earth 110m uses -99 for these European source-country codes.
    country_codes.update({"NO", "FR", "XK"})
    country_codes.discard(None)
    country_codes.discard("-99")
    return np.asarray(intersects_xy(unary_union(polygons), lon, lat), dtype=bool), country_codes


def write_csv(rows: list[dict]) -> None:
    temporary = OUTPUT_CSV.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["station_id", "station_name", "country_code", "longitude", "latitude"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, OUTPUT_CSV)


def main() -> None:
    with xr.open_dataset(MONITOR_PATH) as ds:
        if ds.O3.dims != ("station", "time"):
            raise ValueError("O3 must have dimensions ('station', 'time')")
        ids = np.asarray(ds.station_code.values).astype(str)
        names = np.asarray(ds.station_name.values).astype(str)
        countries = np.asarray(ds.country_code.values).astype(str)
        lon = parse_numeric(ds.longitude.values, "longitude")
        lat = parse_numeric(ds.latitude.values, "latitude")
        historical = has_historical_observation(ds.O3)
        first_time = str(np.asarray(ds.time.values).min())
        last_time = str(np.asarray(ds.time.values).max())

    in_europe, european_country_codes = geographic_europe(lon, lat)
    # Keep stations reported by a European national network even when a coarse
    # 110m boundary omits an island or places a border coordinate imperfectly.
    included = historical & (in_europe | np.isin(countries, list(european_country_codes)))
    rows = [{"station_id": ids[index], "station_name": names[index], "country_code": countries[index],
             "longitude": float(lon[index]), "latitude": float(lat[index])}
            for index in np.flatnonzero(included)]
    write_csv(rows)

    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(13.2, 8.5), subplot_kw={"projection": projection})
    ax.set_extent([-25.05, 44.95, 29.95, 71.95], crs=projection)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#f5f3ed", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#dcecf5", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.45, edgecolor="#5a5a5a", zorder=1)
    ax.coastlines(resolution="110m", linewidth=0.65, zorder=1)
    lines = ax.gridlines(draw_labels=True, linewidth=0.25, color="0.4", alpha=0.45, linestyle=":")
    lines.top_labels = False
    lines.right_labels = False

    italy = included & (countries == "IT")
    other = included & ~italy
    ax.scatter(lon[other], lat[other], s=8, c="#174a7e", alpha=0.62, linewidths=0,
               transform=projection, zorder=2, label=f"Other European stations ({other.sum():,})")
    ax.scatter(lon[italy], lat[italy], s=11, c="#c83c36", alpha=0.78, linewidths=0,
               transform=projection, zorder=3, label=f"Italy ({italy.sum():,})")
    ax.legend(loc="lower left", frameon=True, framealpha=0.96, fontsize=10)
    ax.set_title("Historical ground-level O₃ monitoring-station distribution in Europe", fontsize=15, pad=12)
    fig.text(0.5, 0.035,
             f"{included.sum():,} stations reported by European networks with ≥1 valid historical hourly O₃ observation; "
             f"source time axis: {first_time[:10]} to {last_time[:10]}. Italy is highlighted after EEA official-data integration.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.105)
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {included.sum():,} historical European stations to {OUTPUT_CSV} and {OUTPUT_STEM}.png/.pdf")


if __name__ == "__main__":
    main()