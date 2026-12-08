#!/usr/bin/env python3
"""Merge downloaded EBAS hourly O3 observations into the local monitor NetCDF.

The script intentionally writes a new file and never modifies the original
``EU_monitor_hourly_O3_combined.nc``.  It accepts EBAS NASA-Ames files exported
with ``Flags = none``; EBAS has already replaced invalid observations with its
missing-value sentinel in that export.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr
from netCDF4 import Dataset


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MONITOR_DIR = DATA_DIR / "monitorSite"
DEFAULT_SOURCE = MONITOR_DIR / "EU_monitor_hourly_O3_combined.nc"
DEFAULT_EBAS_DIR = MONITOR_DIR / "ebas_italy_all_years"
DEFAULT_OUTPUT = MONITOR_DIR / "EU_monitor_hourly_O3_combined_all_ebas.nc"
TIME_CHUNK = 25_066


def header_value(lines: list[str], label: str) -> str:
    prefix = f"{label}:"
    for line in lines:
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    raise ValueError(f"Missing {label!r} in EBAS header")


def parse_ebas_file(path: Path) -> tuple[dict[str, str], np.ndarray, np.ndarray]:
    """Read EBAS NASA-Ames 1-hour arithmetic-mean O3 in µg m⁻³."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header_lines = int(lines[0].split()[0])
    header = lines[:header_lines]
    columns = lines[header_lines - 1].split()
    if columns[:2] != ["starttime", "endtime"]:
        raise ValueError(f"Unexpected EBAS data columns in {path.name}")

    # The first ozone column is the arithmetic mean in µg/m3.  The EBAS export
    # places its definition at header line 14 (zero-index 13) after the first
    # dependent-variable description.
    if not header[13].startswith("ozone, ug/m3"):
        raise ValueError(f"First O3 column is not in µg/m³ in {path.name}")
    reference = datetime(*map(int, header[6].split()[:3]), tzinfo=timezone.utc)
    raw = np.loadtxt(lines[header_lines:], ndmin=2)
    start_days, o3 = raw[:, 0], raw[:, 2]
    # In NASA-Ames 1001 the first missing-value field belongs to ``endtime``;
    # the first O3 value is therefore the second field.
    missing = float(header[11].split()[1])
    times = np.array(
        [np.datetime64(reference.replace(tzinfo=None)) + np.timedelta64(round(days * 86_400), "s") for days in start_days],
        dtype="datetime64[ns]",
    )
    o3 = np.asarray(o3, dtype=np.float32)
    o3[np.isclose(o3, missing)] = np.nan
    metadata = {
        "station_code": header_value(header, "Station code"),
        "station_name": header_value(header, "Station name"),
        "latitude": header_value(header, "Station latitude"),
        "longitude": header_value(header, "Station longitude"),
        "country": "Italy",
        "country_code": "IT",
        "timezone": "UTC",
        "creation_date": header_value(header, "File creation"),
        "source": "EBAS/NILU (EMEP, level 2)",
    }
    metadata["station"] = metadata["station_code"]
    return metadata, times, o3


def collect_observations(
    ebas_dir: Path, target_time: np.ndarray, existing_codes: set[str]
) -> tuple[list[tuple[dict[str, str], np.ndarray]], int]:
    records: dict[str, tuple[dict[str, str], np.ndarray]] = {}
    conflicting_duplicates = 0
    for path in sorted(ebas_dir.glob("*.nas")):
        metadata, times, values = parse_ebas_file(path)
        code = metadata["station_code"]
        if code in existing_codes:
            raise ValueError(f"EBAS station {code} already exists in the source NetCDF")
        row = records.setdefault(code, (metadata, np.full(target_time.size, np.nan, dtype=np.float32)))[1]
        indices = np.searchsorted(target_time, times)
        valid = (indices < target_time.size) & (target_time[indices] == times)
        target_indices = indices[valid]
        incoming = values[valid]
        existing = row[target_indices]
        both_finite = np.isfinite(existing) & np.isfinite(incoming)
        conflicting_duplicates += int(
            (both_finite & ~np.isclose(existing, incoming, rtol=0, atol=1e-5)).sum()
        )
        # EBAS can contain a short special campaign overlapping a standard
        # annual Level-2 record. Preserve the first (annual) record and use
        # later files only to fill missing hours.
        use = ~np.isfinite(existing)
        row[target_indices[use]] = incoming[use]
    if not records:
        raise FileNotFoundError(f"No EBAS .nas files found in {ebas_dir}")
    return [records[code] for code in sorted(records)], conflicting_duplicates


def copy_with_supplements(source_path: Path, output_path: Path, records: list[tuple[dict[str, str], np.ndarray]]) -> None:
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()
    with Dataset(source_path) as src, Dataset(temp_path, "w", format="NETCDF4") as dst:
        old_count = len(src.dimensions["station"])
        new_count = old_count + len(records)
        for name, dimension in src.dimensions.items():
            dst.createDimension(name, new_count if name == "station" else len(dimension))
        dst.setncatts({name: src.getncattr(name) for name in src.ncattrs()})
        dst.setncattr("number_of_stations", new_count)
        dst.setncattr("supplement_source", "EBAS/NILU NASA-Ames export, downloaded 2026-07-21")
        dst.setncattr("supplement_station_count", len(records))

        for name, variable in src.variables.items():
            kwargs: dict = {}
            if "_FillValue" in variable.ncattrs():
                kwargs["fill_value"] = variable.getncattr("_FillValue")
            if name == "O3":
                kwargs.update(zlib=True, complevel=5, shuffle=True, chunksizes=(162, TIME_CHUNK))
            target = dst.createVariable(name, variable.datatype, variable.dimensions, **kwargs)
            target.setncatts({key: variable.getncattr(key) for key in variable.ncattrs() if key != "_FillValue"})
            if name == "O3":
                for start in range(0, old_count, 162):
                    stop = min(old_count, start + 162)
                    for time_start in range(0, len(src.dimensions["time"]), TIME_CHUNK):
                        time_stop = min(time_start + TIME_CHUNK, len(src.dimensions["time"]))
                        target[start:stop, time_start:time_stop] = variable[start:stop, time_start:time_stop]
                additions = np.stack([values for _, values in records])
                target[old_count:new_count, :] = additions
            elif variable.dimensions == ("station",):
                target[:old_count] = variable[:]
                additions = np.asarray([metadata[name] for metadata, _ in records], dtype=variable.dtype)
                target[old_count:new_count] = additions
            else:
                target[:] = variable[:]
    temp_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--ebas-dir", type=Path, default=DEFAULT_EBAS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    with Dataset(args.source) as source:
        existing_codes = set(np.asarray(source.variables["station_code"][:]).astype(str))
    with xr.open_dataset(args.source) as source:
        target_time = np.asarray(source.time.values, dtype="datetime64[ns]")
    records, conflicting_duplicates = collect_observations(args.ebas_dir, target_time, existing_codes)
    copy_with_supplements(args.source, args.output, records)
    print(f"Wrote {args.output} with {len(records)} EBAS stations: {', '.join(metadata['station_code'] for metadata, _ in records)}")
    if conflicting_duplicates:
        print(f"Retained annual-record values for {conflicting_duplicates} conflicting duplicate EBAS hours.")


if __name__ == "__main__":
    main()