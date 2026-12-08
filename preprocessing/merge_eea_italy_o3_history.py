#!/usr/bin/env python3
"""Merge official EEA Italian hourly O3 archives into the project monitor NetCDF.

Inputs are the public EEA Download Service's verified E1a archive (2013--2024)
and AirBase historical archive (2002--2012), plus Data Flow D metadata.  EEA
publishes hourly timestamps in fixed UTC+1; this script subtracts one hour so
that the merged values use the UTC time axis of the project NetCDF.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MONITOR_DIR = DATA_DIR / "monitorSite"
DEFAULT_SOURCE = MONITOR_DIR / "EU_monitor_hourly_O3_combined.nc"
DEFAULT_E1A = MONITOR_DIR / "eea_italy_o3_all_history"
DEFAULT_AIRBASE = MONITOR_DIR / "eea_italy_o3_airbase_2002_2012"
DEFAULT_METADATA = MONITOR_DIR / "eea_italy_metadata" / "DataExtract.csv"
DEFAULT_OUTPUT = MONITOR_DIR / "EU_monitor_hourly_O3_combined_eea_italy_history.nc"
TIME_CHUNK = 25_066
CODE_PATTERN = re.compile(r"(IT\d{4}A)")


def station_code(path: Path) -> str | None:
    match = CODE_PATTERN.search(path.name)
    return match.group(1) if match else None


def official_metadata(path: Path) -> dict[str, dict[str, str]]:
    frame = pd.read_csv(path, low_memory=False)
    frame = frame[frame["Air Pollutant"].eq("O3")].copy()
    frame["Longitude"] = pd.to_numeric(frame["Longitude"], errors="coerce")
    frame["Latitude"] = pd.to_numeric(frame["Latitude"], errors="coerce")
    frame = frame[np.isfinite(frame["Longitude"]) & np.isfinite(frame["Latitude"])]
    # Metadata can list several instrument configurations for a station. All
    # use the same location and name, so retain one deterministic record.
    frame = frame.sort_values(["Air Quality Station EoI Code", "Year"]).drop_duplicates(
        "Air Quality Station EoI Code", keep="last"
    )
    return {
        str(row["Air Quality Station EoI Code"]): {
            "station": str(row["Air Quality Station EoI Code"]),
            "station_code": str(row["Air Quality Station EoI Code"]),
            "station_name": str(row["Air Quality Station Name"]),
            "longitude": str(float(row["Longitude"])),
            "latitude": str(float(row["Latitude"])),
            "country": "Italy",
            "country_code": "IT",
            "timezone": "UTC",
            "creation_date": "2026-07-21",
            "source": "EEA Air Quality Download Service (E1a/AirBase)",
        }
        for _, row in frame.iterrows()
    }


def read_hourly(path: Path, target_time: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    frame = pd.read_parquet(path, columns=["Start", "Value", "Unit", "AggType", "Validity"])
    frame = frame[(frame["AggType"] == "hour") & (frame["Unit"] == "ug.m-3") & (frame["Validity"] == 1)]
    if frame.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), 0
    # EEA hourly Parquet Start/End values are fixed UTC+1, not local daylight
    # time. Convert them to the UTC convention used by this project.
    times = pd.to_datetime(frame["Start"]).to_numpy(dtype="datetime64[ns]") - np.timedelta64(1, "h")
    values = pd.to_numeric(frame["Value"], errors="coerce").to_numpy(dtype=np.float32)
    indices = np.searchsorted(target_time, times)
    within_axis = indices < target_time.size
    exact_time = np.zeros(indices.size, dtype=bool)
    exact_time[within_axis] = target_time[indices[within_axis]] == times[within_axis]
    usable = within_axis & exact_time & np.isfinite(values)
    return indices[usable], values[usable], int((~usable).sum())


def collect_records(e1a_dir: Path, airbase_dir: Path, metadata: dict[str, dict[str, str]],
                    target_time: np.ndarray, existing_codes: set[str]) -> tuple[list[tuple[dict[str, str], np.ndarray]], dict]:
    paths_by_code: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for priority, directory in ((0, e1a_dir), (1, airbase_dir)):
        for path in sorted(directory.glob("*.parquet")):
            code = station_code(path)
            if code and code in metadata:
                paths_by_code[code].append((priority, path))
    records = []
    out_of_axis = 0
    source_files = 0
    for code in sorted(paths_by_code):
        series = np.full(target_time.size, np.nan, dtype=np.float32)
        # E1a is preferred over AirBase when rare time stamps overlap.
        for _, path in sorted(paths_by_code[code]):
            indices, values, outside = read_hourly(path, target_time)
            out_of_axis += outside
            source_files += 1
            use = ~np.isfinite(series[indices])
            series[indices[use]] = values[use]
        if np.isfinite(series).any():
            records.append((metadata[code], series))
    qa = {
        "metadata_o3_stations": len(metadata),
        "official_parquet_files_used": source_files,
        "stations_matched_existing_id": len(set(paths_by_code) & existing_codes),
        "stations_new_to_source": len(set(paths_by_code) - existing_codes),
        "valid_hourly_values_added": int(sum(np.isfinite(values).sum() for _, values in records)),
        "records_outside_project_time_axis": out_of_axis,
    }
    return records, qa


def merge(source: Path, e1a_dir: Path, airbase_dir: Path, metadata_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    metadata = official_metadata(metadata_path)
    with Dataset(source) as src:
        existing_station_codes = np.asarray(src.variables["station_code"][:]).astype(str)
        existing_codes = set(existing_station_codes)
    with xr.open_dataset(source) as source_dataset:
        target_time = np.asarray(source_dataset.time.values, dtype="datetime64[ns]")
    records, qa = collect_records(e1a_dir, airbase_dir, metadata, target_time, existing_codes)
    if not records:
        raise RuntimeError("No official EEA records could be added")
    existing_indices = {code: index for index, code in enumerate(existing_station_codes)}
    updates = {existing_indices[metadata["station_code"]]: values for metadata, values in records
               if metadata["station_code"] in existing_indices}
    additions = [(metadata, values) for metadata, values in records if metadata["station_code"] not in existing_indices]

    temporary = output.with_suffix(output.suffix + ".tmp")
    with Dataset(source) as src, Dataset(temporary, "w", format="NETCDF4") as dst:
        old_count = len(src.dimensions["station"])
        new_count = old_count + len(additions)
        for name, dimension in src.dimensions.items():
            dst.createDimension(name, new_count if name == "station" else len(dimension))
        dst.setncatts({name: src.getncattr(name) for name in src.ncattrs()})
        dst.setncattr("number_of_stations", new_count)
        dst.setncattr("eea_italy_history_source", "EEA Download Service: verified E1a and historical AirBase, downloaded 2026-07-21")
        dst.setncattr("eea_italy_history_station_count", len(records))
        dst.setncattr("eea_italy_history_existing_station_updates", len(updates))
        dst.setncattr("eea_italy_history_timestamp_conversion", "EEA fixed UTC+1 hourly timestamps converted to UTC by subtracting one hour")
        for name, variable in src.variables.items():
            kwargs = {"fill_value": variable.getncattr("_FillValue")} if "_FillValue" in variable.ncattrs() else {}
            if name == "O3":
                kwargs.update(zlib=True, complevel=5, shuffle=True, chunksizes=(162, TIME_CHUNK))
            target = dst.createVariable(name, variable.datatype, variable.dimensions, **kwargs)
            target.setncatts({key: variable.getncattr(key) for key in variable.ncattrs() if key != "_FillValue"})
            if name == "O3":
                for start in range(0, old_count, 162):
                    stop = min(old_count, start + 162)
                    for time_start in range(0, len(src.dimensions["time"]), TIME_CHUNK):
                        time_stop = min(time_start + TIME_CHUNK, len(src.dimensions["time"]))
                        block = variable[start:stop, time_start:time_stop]
                        for station_index, values in updates.items():
                            if start <= station_index < stop:
                                replacement = values[time_start:time_stop]
                                valid = np.isfinite(replacement)
                                block[station_index - start, valid] = replacement[valid]
                        target[start:stop, time_start:time_stop] = block
                target[old_count:new_count, :] = np.stack([values for _, values in additions])
            elif variable.dimensions == ("station",):
                target[:old_count] = variable[:]
                target[old_count:new_count] = np.asarray([metadata[name] for metadata, _ in additions], dtype=variable.dtype)
            else:
                target[:] = variable[:]
    temporary.replace(output)
    qa.update({"stations_with_official_series": len(records), "stations_added": len(additions),
               "source_stations": old_count, "merged_stations": new_count, "output": str(output)})
    return qa


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--e1a-dir", type=Path, default=DEFAULT_E1A)
    parser.add_argument("--airbase-dir", type=Path, default=DEFAULT_AIRBASE)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(merge(args.source, args.e1a_dir, args.airbase_dir, args.metadata, args.output))


if __name__ == "__main__":
    main()
