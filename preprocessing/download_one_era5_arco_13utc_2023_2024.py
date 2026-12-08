import argparse
from pathlib import Path
import pandas as pd
import xarray as xr

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Google Cloud ARCO ERA5 analysis-ready 0.25° hourly Zarr
ZARR_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

YEARS = [2023, 2024]
MONTHS = [f"{m:02d}" for m in range(1, 13)]

LAT_MIN = 30.0
LAT_MAX = 72.0
LON_MIN = -25.0
LON_MAX = 45.0

VARIABLES = {
    "d2m": {
        "arco_name": "2m_dewpoint_temperature",
        "root": DATA_DIR / "era5" / "era5_d2m",
    },
    "sp": {
        "arco_name": "surface_pressure",
        "root": DATA_DIR / "era5" / "era5_sp",
    },
    "ssrdc": {
        "arco_name": "surface_solar_radiation_downward_clear_sky",
        "root": DATA_DIR / "era5" / "era5_ssrdc",
    },
    "t2m": {
        "arco_name": "2m_temperature",
        "root": DATA_DIR / "era5" / "era5_t2m",
    },
    "u10": {
        "arco_name": "10m_u_component_of_wind",
        "root": DATA_DIR / "era5" / "era5_u10",
    },
    "v10": {
        "arco_name": "10m_v_component_of_wind",
        "root": DATA_DIR / "era5" / "era5_v10",
    },
}


def open_arco():
    print("[OPEN] Google ARCO ERA5 Zarr", flush=True)

    ds = xr.open_zarr(
        ZARR_URL,
        chunks=None,
        storage_options={"token": "anon"},
    )

    # 按数据集 metadata 约束有效时间
    if "valid_time_start" in ds.attrs and "valid_time_stop" in ds.attrs:
        ds = ds.sel(time=slice(ds.attrs["valid_time_start"], ds.attrs["valid_time_stop"]))

    return ds


def subset_europe_13utc_month(ds, var_name, year, month):
    start = f"{year}-{month}-01 13:00:00"
    end = (pd.Timestamp(f"{year}-{month}-01") + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d 13:00:00")

    da = ds[var_name].sel(time=slice(start, end))

    # 只保留每天 13:00 UTC
    da = da.sel(time=da["time"].dt.hour == 13)

    # latitude 可能是升序，也可能是降序，自动判断
    lat = da["latitude"].values
    if lat[0] > lat[-1]:
        da = da.sel(latitude=slice(LAT_MAX, LAT_MIN))
    else:
        da = da.sel(latitude=slice(LAT_MIN, LAT_MAX))

    # longitude 有两种可能：
    # 1. -180 到 180：直接 slice(-25, 45)
    # 2. 0 到 360：欧洲西经 -25 要换成 335，再和 0-45 拼接
    lon = da["longitude"].values

    if lon.min() >= 0 and lon.max() > 180:
        west_part = da.sel(longitude=slice(360 + LON_MIN, 360))
        east_part = da.sel(longitude=slice(0, LON_MAX))
        da = xr.concat([west_part, east_part], dim="longitude")

        # 把 335..360 改成 -25..0，方便后面和 CAMS/TROPOMI 对齐
        new_lon = ((da["longitude"] + 180) % 360) - 180
        da = da.assign_coords(longitude=new_lon)
        da = da.sortby("longitude")
    else:
        da = da.sel(longitude=slice(LON_MIN, LON_MAX))

    return da.to_dataset(name=var_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("var", choices=list(VARIABLES.keys()))
    args = parser.parse_args()

    var_short = args.var
    var_name = VARIABLES[var_short]["arco_name"]
    root = VARIABLES[var_short]["root"]

    raw_dir = root / "raw"
    logs_dir = root / "logs"

    raw_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"========== START ARCO ERA5 {var_short.upper()} 13UTC ==========", flush=True)
    print(f"ARCO variable: {var_name}", flush=True)
    print(f"Root: {root}", flush=True)
    print(f"Lat: {LAT_MIN} to {LAT_MAX}", flush=True)
    print(f"Lon: {LON_MIN} to {LON_MAX}", flush=True)

    ds = open_arco()

    if var_name not in ds:
        print("[ERROR] Variable not found in ARCO dataset.", flush=True)
        print(f"Required variable: {var_name}", flush=True)
        print("Available variables containing similar keywords:", flush=True)
        for name in ds.data_vars:
            if var_short in name or var_name.split("_")[0] in name:
                print(name, flush=True)
        raise SystemExit(1)

    failed = []

    for year in YEARS:
        for month in MONTHS:
            target = raw_dir / f"era5_{var_short}_europe_13utc_{year}_{month}.nc"

            if target.exists() and target.stat().st_size > 0:
                print(f"[SKIP] already exists: {target}", flush=True)
                continue

            if target.exists() and target.stat().st_size == 0:
                target.unlink()

            print(f"[READ/SAVE TRY] var={var_short}, year={year}, month={month}", flush=True)

            try:
                out = subset_europe_13utc_month(ds, var_name, year, month)

                # load 后再写，避免网络流式读取中断导致半文件
                out = out.load()
                temporary = target.with_suffix(".tmp.nc")
                out.to_netcdf(temporary)
                temporary.replace(target)

                print(f"[OK] {target}", flush=True)

            except Exception as e:
                print(f"[FAILED] var={var_short}, year={year}, month={month}", flush=True)
                print(str(e)[:2000], flush=True)
                failed.append((var_short, year, month))

                if target.exists() and target.stat().st_size == 0:
                    target.unlink()

    print(f"\n========== ARCO ERA5 {var_short.upper()} SUMMARY ==========", flush=True)

    if failed:
        failed_log = logs_dir / f"{var_short}_arco_failed_months.txt"
        with open(failed_log, "w") as f:
            for var_short, year, month in failed:
                f.write(f"{var_short},{year},{month}\n")

        print("Failed months:", flush=True)
        for item in failed:
            print(item, flush=True)

        print(f"Failed list saved to: {failed_log}", flush=True)
    else:
        print(f"All ARCO ERA5 {var_short.upper()} 13UTC files saved successfully.", flush=True)


if __name__ == "__main__":
    main()
