#!/usr/bin/env python3
"""Integrate CAMS ozone profiles to the first WMO thermal tropopause.

CAMS concentrations are defined at heights above ground level (AGL). The Jülich
ERA5 tropopause and surface heights are interpolated to the CAMS grid, then
subtracted to obtain a tropopause height AGL. Concentration is treated as linear
between CAMS levels and constant above the highest (5000 m) CAMS level.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from contextlib import ExitStack
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr

LEVELS_M = np.array([0, 50, 100, 250, 500, 750, 1000, 2000, 3000, 5000], dtype=np.float64)
PRODUCT_BY_YEAR = {2023: "validated_reanalysis", 2024: "interim_reanalysis"}
AVOGADRO_MOL_1 = 6.02214076e23
O3_MOLAR_MASS_G_MOL = 48.0
DU_MOLECULES_M2 = 2.687e20
UG_M2_PER_DU = O3_MOLAR_MASS_G_MOL / AVOGADRO_MOL_1 * DU_MOLECULES_M2 * 1e6
EXPECTED_O3_UNITS = {"µg/m3", "μg/m3", "ug/m3", "µg m-3", "μg m-3", "ug m-3"}
DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_CAMS_DIR = DATA_DIR / "cams/cams_europe_o3/cams_O3"
DEFAULT_TROPOPAUSE_DIR = DATA_DIR / "era5/era5_tropopause_direct_height/processed"
DEFAULT_OUTPUT_DIR = DATA_DIR / "processed_data/cams_o3_integral"
DEFAULT_LOG_DIR = DATA_DIR / "cams/logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2023-01-01", type=parse_date)
    parser.add_argument("--end-date", default="2024-12-31", type=parse_date)
    parser.add_argument("--cams-dir", type=Path, default=DEFAULT_CAMS_DIR)
    parser.add_argument("--tropopause-dir", type=Path, default=DEFAULT_TROPOPAUSE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate all inputs without integrating")
    return parser.parse_args()


def parse_date(value: str) -> date:
    if not DATE_RE.match(value):
        raise argparse.ArgumentTypeError(f"Invalid date: {value}; expected YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def iter_dates(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def setup_logging(log_dir: Path) -> tuple[logging.Logger, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"integrate_cams_o3_column_{stamp}.log"
    logger = logging.getLogger("cams_o3_integral")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger, log_path


def cams_file(cams_dir: Path, product: str, year: int, month: int, level: int) -> Path:
    return cams_dir / (
        f"cams_europe_o3_{product}_{year}_{month:02d}_level{level}m_13UTC.nc"
    )


def select_month_product(cams_dir: Path, year: int, month: int) -> tuple[str, list[Path]]:
    preferred = PRODUCTS if year == 2023 else PRODUCTS[::-1]
    missing_by_product: dict[str, list[int]] = {}
    for product in preferred:
        paths = [cams_file(cams_dir, product, year, month, int(level)) for level in LEVELS_M]
        missing = [int(level) for level, path in zip(LEVELS_M, paths) if not path.is_file() or path.stat().st_size == 0]
        if not missing:
            return product, paths
        missing_by_product[product] = missing
    raise FileNotFoundError(
        f"No complete CAMS product for {year}-{month:02d}; missing levels: {missing_by_product}"
    )


def tropopause_file(tropopause_dir: Path, day: date) -> Path:
    return tropopause_dir / (
        f"era5_tropopause_direct_height_europe_13utc_{day:%Y_%m_%d}.nc"
    )


def output_file(output_dir: Path, day: date) -> Path:
    return output_dir / f"cams_o3_tropospheric_column_europe_13utc_{day:%Y_%m_%d}.nc"


def find_o3_variable(ds: xr.Dataset) -> str:
    matches = [
        name for name, var in ds.data_vars.items()
        if var.attrs.get("standard_name") == "mass_concentration_of_ozone_in_air"
    ]
    if not matches and "o3" in ds.data_vars:
        matches = ["o3"]
    if len(matches) != 1:
        raise ValueError(f"Expected one ozone concentration variable, found {matches}")
    return matches[0]


def validate_o3_units(units: str) -> None:
    if units.strip() not in EXPECTED_O3_UNITS:
        raise ValueError(f"Unsupported ozone units {units!r}; expected micrograms per cubic metre")


def validate_time(ds: xr.Dataset, expected: date, source: Path) -> str:
    names = [name for name in ("time", "valid_time") if name in ds.coords]
    if len(names) != 1:
        raise ValueError(f"Expected one time coordinate in {source}, found {names}")
    time_name = names[0]
    values = np.asarray(ds[time_name].values).astype("datetime64[ns]")
    target = np.datetime64(f"{expected.isoformat()}T13:00:00", "ns")
    if np.count_nonzero(values == target) != 1:
        raise ValueError(f"Expected exactly one {target} record in {source}")
    return time_name


def validate_month(paths: list[Path], year: int, month: int) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    expected_days = (date(year + (month == 12), month % 12 + 1, 1) - date(year, month, 1)).days
    reference_time: np.ndarray | None = None
    reference_lat: np.ndarray | None = None
    reference_lon: np.ndarray | None = None
    o3_name: str | None = None
    for path in paths:
        with xr.open_dataset(path) as ds:
            current_o3 = find_o3_variable(ds)
            validate_o3_units(str(ds[current_o3].attrs.get("units", "")))
            if not {"time", "lat", "lon"}.issubset(ds[current_o3].dims):
                raise ValueError(f"Unexpected ozone dimensions in {path}: {ds[current_o3].dims}")
            times = np.asarray(ds.time.values).astype("datetime64[ns]")
            expected_times = np.arange(
                np.datetime64(f"{year:04d}-{month:02d}-01T13:00:00"),
                np.datetime64(f"{year:04d}-{month:02d}-01T13:00:00") + np.timedelta64(expected_days, "D"),
                np.timedelta64(1, "D"),
            ).astype("datetime64[ns]")
            if not np.array_equal(times, expected_times):
                raise ValueError(f"Incomplete or non-13UTC time axis in {path}")
            lat = np.asarray(ds.lat.values)
            lon = np.asarray(ds.lon.values)
            if lat.ndim != 1 or lon.ndim != 1 or not np.all(np.diff(lat) > 0) or not np.all(np.diff(lon) > 0):
                raise ValueError(f"CAMS lat/lon must be ascending 1-D coordinates in {path}")
            if reference_time is None:
                reference_time, reference_lat, reference_lon, o3_name = times, lat, lon, current_o3
            elif not (
                np.array_equal(times, reference_time)
                and lat.shape == reference_lat.shape
                and lon.shape == reference_lon.shape
                and np.allclose(lat, reference_lat, rtol=0.0, atol=1e-5)
                and np.allclose(lon, reference_lon, rtol=0.0, atol=1e-5)
                and current_o3 == o3_name
            ):
                raise ValueError(f"CAMS layers have inconsistent variables, times, or grids: {path}")
    assert o3_name is not None and reference_time is not None and reference_lat is not None and reference_lon is not None
    return o3_name, reference_time, reference_lat, reference_lon


def validate_tropopause_dataset(ds: xr.Dataset, day: date, source: Path) -> str:
    time_name = validate_time(ds, day, source)
    for name, long_name in (("wmo_1st_z", "WMO 1st tropopause height"), ("zs", "surface height")):
        if name not in ds.data_vars:
            raise ValueError(f"Missing {name} in {source}")
        var = ds[name]
        if var.attrs.get("units") != "km" or var.attrs.get("long_name") != long_name:
            raise ValueError(f"Unexpected metadata for {name} in {source}: {var.attrs}")
        if not {time_name, "lat", "lon"}.issubset(var.dims):
            raise ValueError(f"Unexpected dimensions for {name} in {source}: {var.dims}")
    return time_name


def audit_inputs(args: argparse.Namespace, logger: logging.Logger) -> None:
    if args.start_date > args.end_date:
        raise ValueError("start-date must not be later than end-date")
    if not args.cams_dir.is_dir() or not args.tropopause_dir.is_dir():
        raise FileNotFoundError("CAMS or tropopause input directory does not exist")

    months = sorted({(day.year, day.month) for day in iter_dates(args.start_date, args.end_date)})
    for year, month in months:
        product, paths = select_month_product(args.cams_dir, year, month)
        o3_name, times, lat, lon = validate_month(paths, year, month)
        logger.info(
            "INPUT CAMS %04d-%02d product=%s variable=%s days=%d grid=%dx%d",
            year, month, product, o3_name, len(times), len(lat), len(lon),
        )

    missing = [path for day in iter_dates(args.start_date, args.end_date) if not (path := tropopause_file(args.tropopause_dir, day)).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} tropopause files; first: {missing[0]}")

    samples = sorted({args.start_date, args.end_date})
    for day in samples:
        path = tropopause_file(args.tropopause_dir, day)
        with xr.open_dataset(path) as ds:
            validate_tropopause_dataset(ds, day, path)
            logger.info(
                "INPUT TROPOPAUSE %s variables=wmo_1st_z,zs units=km grid=%dx%d",
                day, ds.sizes["lat"], ds.sizes["lon"],
            )
    logger.info("Input audit passed for %d days", (args.end_date - args.start_date).days + 1)


def interpolate_tropopause_agl(ds: xr.Dataset, day: date, source: Path, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    time_name = validate_tropopause_dataset(ds, day, source)
    target = np.datetime64(f"{day.isoformat()}T13:00:00", "ns")
    selected = ds[["wmo_1st_z", "zs"]].sel({time_name: target}, drop=True)
    if not np.all(np.diff(selected.lat.values) > 0) or not np.all(np.diff(selected.lon.values) > 0):
        selected = selected.sortby(["lat", "lon"])
    interpolated = selected.interp(
        lat=xr.DataArray(lat, dims="lat"),
        lon=xr.DataArray(lon, dims="lon"),
        method="linear",
    )
    return ((interpolated["wmo_1st_z"] - interpolated["zs"]) * 1000.0).values.astype(np.float64)


def integrate_profile(concentration: np.ndarray, top_agl_m: np.ndarray) -> np.ndarray:
    """Integrate a (level, lat, lon) profile to a per-cell top height."""
    if concentration.shape[0] != len(LEVELS_M) or concentration.shape[1:] != top_agl_m.shape:
        raise ValueError("Concentration profile and tropopause grid shapes do not match")
    column = np.zeros(top_agl_m.shape, dtype=np.float64)
    valid = np.isfinite(top_agl_m) & (top_agl_m >= 0.0)

    for index in range(len(LEVELS_M) - 1):
        lower, upper = LEVELS_M[index], LEVELS_M[index + 1]
        c0 = concentration[index].astype(np.float64, copy=False)
        c1 = concentration[index + 1].astype(np.float64, copy=False)
        thickness = np.clip(top_agl_m - lower, 0.0, upper - lower)
        segment_needed = valid & (thickness > 0.0)
        segment_valid = np.isfinite(c0) & np.isfinite(c1)
        valid &= ~segment_needed | segment_valid
        fraction = thickness / (upper - lower)
        c_top = c0 + (c1 - c0) * fraction
        area = 0.5 * (c0 + c_top) * thickness
        column += np.where(segment_needed & segment_valid, area, 0.0)

    extension = np.maximum(top_agl_m - LEVELS_M[-1], 0.0)
    extension_needed = valid & (extension > 0.0)
    c5000 = concentration[-1].astype(np.float64, copy=False)
    valid &= ~extension_needed | np.isfinite(c5000)
    column += np.where(extension_needed & np.isfinite(c5000), c5000 * extension, 0.0)
    column[~valid] = np.nan
    return column


def valid_existing_output(path: Path, day: date, lat: np.ndarray, lon: np.ndarray) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with xr.open_dataset(path) as ds:
            required = {"ozone_column_du", "ozone_column_mass", "tropopause_height_agl"}
            target = np.datetime64(f"{day.isoformat()}T13:00:00", "ns")
            return (
                required.issubset(ds.data_vars)
                and ds.sizes.get("time") == 1
                and np.asarray(ds.time.values).astype("datetime64[ns]")[0] == target
                and np.array_equal(ds.lat.values, lat)
                and np.array_equal(ds.lon.values, lon)
            )
    except Exception:
        return False


def write_output(
    path: Path,
    day: date,
    product: str,
    lat: np.ndarray,
    lon: np.ndarray,
    mass: np.ndarray,
    top_agl_m: np.ndarray,
) -> None:
    time = np.array([np.datetime64(f"{day.isoformat()}T13:00:00", "ns")])
    mass32 = mass.astype(np.float32)
    du32 = (mass / UG_M2_PER_DU).astype(np.float32)
    top32 = top_agl_m.astype(np.float32)
    ds = xr.Dataset(
        data_vars={
            "ozone_column_du": (("time", "lat", "lon"), du32[None, ...]),
            "ozone_column_mass": (("time", "lat", "lon"), mass32[None, ...]),
            "tropopause_height_agl": (("time", "lat", "lon"), top32[None, ...]),
        },
        coords={"time": time, "lat": lat, "lon": lon},
        attrs={
            "title": "CAMS European tropospheric ozone column to the first WMO thermal tropopause",
            "summary": "CAMS ozone integrated on heights above ground using trapezoids; above 5000 m the 5000 m concentration is held constant.",
            "CAMS_product": product,
            "CAMS_levels_m_agl": ",".join(str(int(level)) for level in LEVELS_M),
            "tropopause_source": "Juelich Reanalysis Tropopause Data Repository v2 ERA5, wmo_1st_z",
            "height_reference": "tropopause_height_agl = 1000 * (wmo_1st_z - zs)",
            "horizontal_interpolation": "bilinear (xarray linear interpolation); no edge nearest-neighbour filling",
            "integration_method": "piecewise-linear trapezoidal integration truncated at tropopause_height_agl; constant CAMS 5000 m concentration above 5000 m",
            "DU_conversion": f"1 DU = {DU_MOLECULES_M2:.6e} molecules m-2 = {UG_M2_PER_DU:.9g} ug m-2, using O3 molar mass {O3_MOLAR_MASS_G_MOL} g mol-1 and N_A {AVOGADRO_MOL_1:.8e} mol-1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "Conventions": "CF-1.8",
        },
    )
    ds["time"].attrs.update({"standard_name": "time", "long_name": "valid time"})
    ds["lat"].attrs.update({"standard_name": "latitude", "long_name": "latitude", "units": "degrees_north", "axis": "Y"})
    ds["lon"].attrs.update({"standard_name": "longitude", "long_name": "longitude", "units": "degrees_east", "axis": "X"})
    ds["ozone_column_du"].attrs.update({
        "long_name": "tropospheric ozone column to first WMO thermal tropopause",
        "units": "DU",
    })
    ds["ozone_column_mass"].attrs.update({
        "long_name": "tropospheric ozone mass column to first WMO thermal tropopause",
        "units": "ug m-2",
    })
    ds["tropopause_height_agl"].attrs.update({
        "long_name": "first WMO thermal tropopause height above ground level interpolated to CAMS grid",
        "units": "m",
        "positive": "up",
    })
    encoding = {
        name: {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan)}
        for name in ds.data_vars
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding)
        tmp.replace(path)
    finally:
        ds.close()
        tmp.unlink(missing_ok=True)


def process(args: argparse.Namespace, logger: logging.Logger) -> list[tuple[date, str]]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[date, str]] = []
    months = sorted({(day.year, day.month) for day in iter_dates(args.start_date, args.end_date)})

    for year, month in months:
        month_start = max(args.start_date, date(year, month, 1))
        month_end_date = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
        month_end = min(args.end_date, month_end_date)
        product, paths = select_month_product(args.cams_dir, year, month)
        o3_name, _, lat, lon = validate_month(paths, year, month)
        logger.info("PROCESS MONTH %04d-%02d product=%s", year, month, product)

        with ExitStack() as stack:
            datasets = [stack.enter_context(xr.open_dataset(path)) for path in paths]
            for day in iter_dates(month_start, month_end):
                out = output_file(args.output_dir, day)
                try:
                    if not args.overwrite and valid_existing_output(out, day, lat, lon):
                        logger.info("SKIP %s valid output exists", day)
                        continue
                    target = np.datetime64(f"{day.isoformat()}T13:00:00", "ns")
                    profile = np.stack([
                        np.asarray(ds[o3_name].sel(time=target).values, dtype=np.float64)
                        for ds in datasets
                    ])
                    tp_path = tropopause_file(args.tropopause_dir, day)
                    with xr.open_dataset(tp_path) as tp_ds:
                        top_agl_m = interpolate_tropopause_agl(tp_ds, day, tp_path, lat, lon)
                    mass = integrate_profile(profile, top_agl_m)
                    write_output(out, day, product, lat, lon, mass, top_agl_m)

                    valid = np.isfinite(mass)
                    top_valid = np.isfinite(top_agl_m) & (top_agl_m >= 0)
                    if np.any(valid):
                        logger.info(
                            "OK %s valid=%.4f mass_ug_m2[min=%.3f mean=%.3f max=%.3f] DU[min=%.4f mean=%.4f max=%.4f] H<5km=%.4f H>5km=%.4f",
                            day, valid.mean(), np.nanmin(mass), np.nanmean(mass), np.nanmax(mass),
                            np.nanmin(mass) / UG_M2_PER_DU, np.nanmean(mass) / UG_M2_PER_DU, np.nanmax(mass) / UG_M2_PER_DU,
                            np.mean(top_valid & (top_agl_m < 5000)), np.mean(top_valid & (top_agl_m > 5000)),
                        )
                    else:
                        raise ValueError("Integrated column contains no valid grid cells")
                except Exception as exc:
                    failures.append((day, str(exc)))
                    logger.exception("FAIL %s: %s", day, exc)
    return failures


def main() -> int:
    args = parse_args()
    logger, log_path = setup_logging(args.log_dir.resolve())
    args.cams_dir = args.cams_dir.resolve()
    args.tropopause_dir = args.tropopause_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    logger.info("START dates=%s..%s output=%s", args.start_date, args.end_date, args.output_dir)
    try:
        audit_inputs(args, logger)
        if args.check_only:
            logger.info("CHECK ONLY complete; log=%s", log_path)
            return 0
        failures = process(args, logger)
    except Exception as exc:
        logger.exception("FATAL: %s", exc)
        return 1

    if failures:
        failed_path = log_path.with_name(log_path.stem + "_failed_dates.txt")
        failed_path.write_text("\n".join(f"{day.isoformat()}\t{message}" for day, message in failures) + "\n")
        logger.error("FINISHED with %d failures; list=%s", len(failures), failed_path)
        return 2
    logger.info("FINISHED successfully; log=%s", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
