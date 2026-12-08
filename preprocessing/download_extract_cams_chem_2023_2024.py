import cdsapi
from pathlib import Path
from time import sleep
import xarray as xr
import zipfile
import tempfile

DATASET = "cams-europe-air-quality-reanalyses"

YEARS = [2023, 2024]
MONTHS = [f"{m:02d}" for m in range(1, 13)]

# CAMS Europe 10个高度层，单位 m
LEVELS = ["0", "50", "100", "250", "500", "750", "1000", "2000", "3000", "5000"]

# 需要下载的3个CAMS化学变量
VARIABLES = {
    "formaldehyde": "hcho",
    "nitrogen_dioxide": "no2",
    "carbon_monoxide": "co",
}

# Match the annual CAMS product used in the reconstruction.
PRODUCT_BY_YEAR = {2023: "validated_reanalysis", 2024: "interim_reanalysis"}

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CAMS_DIR = DATA_DIR / "cams"
LOG_DIR = CAMS_DIR / "logs"



def find_time_name(ds):
    for name in ["time", "valid_time"]:
        if name in ds.coords:
            return name
    raise ValueError(f"No time coordinate found. coords={list(ds.coords)}")


def open_dataset_safely(path):
    """
    CAMS下载结果有时实际是zip压缩包，即使文件名写成.nc。
    这里自动判断：
    1. 如果是真NetCDF，直接打开；
    2. 如果是zip，先解压，再打开里面的.nc文件。
    """
    if zipfile.is_zipfile(path):
        tmpdir = tempfile.TemporaryDirectory()
        tmp_path = Path(tmpdir.name)

        with zipfile.ZipFile(path, "r") as z:
            z.extractall(tmp_path)

        nc_files = list(tmp_path.rglob("*.nc"))

        if not nc_files:
            tmpdir.cleanup()
            raise ValueError(f"Zip file contains no .nc file: {path}")

        ds = xr.open_dataset(nc_files[0], engine="netcdf4")
        return ds, tmpdir

    else:
        ds = xr.open_dataset(path, engine="netcdf4")
        return ds, None


def extract_13utc(raw_file, out_file):
    print(f"[EXTRACT] {raw_file} -> {out_file}", flush=True)

    ds = None
    tmpdir = None

    try:
        ds, tmpdir = open_dataset_safely(raw_file)
        time_name = find_time_name(ds)

        ds13 = ds.sel({time_name: ds[time_name].dt.hour == 13})

        if ds13.sizes.get(time_name, 0) == 0:
            raise ValueError(f"No 13UTC records found in {raw_file}")

        ds13 = ds13.load()
        temp_output = out_file.with_suffix(".tmp.nc")
        ds13.to_netcdf(temp_output)
        temp_output.replace(out_file)

        print(f"[EXTRACT OK] {out_file}", flush=True)

    finally:
        if ds is not None:
            ds.close()
        if tmpdir is not None:
            tmpdir.cleanup()


def download_one(client, variable, var_short, year, month, level):
    species_dir = CAMS_DIR / f"cams_europe_{var_short}"
    raw_dir = species_dir / "raw"
    out_dir = species_dir / f"cams_{var_short.upper()}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    typ = PRODUCT_BY_YEAR[year]
    raw_file = raw_dir / f"cams_europe_{var_short}_{typ}_{year}_{month}_level{level}m.nc"
    out_file = out_dir / f"cams_europe_{var_short}_{typ}_{year}_{month}_level{level}m_13UTC.nc"

    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"[SKIP] already processed: {out_file}", flush=True)
        return True

    request = {
        "variable": [variable],
        "model": ["ensemble"],
        "level": [level],
        "type": [typ],
        "year": [str(year)],
        "month": [month],
    }

    try:
        if raw_file.exists() and raw_file.stat().st_size > 0:
            print(f"[RAW EXISTS] {raw_file}", flush=True)
        else:
            if raw_file.exists() and raw_file.stat().st_size == 0:
                raw_file.unlink()

            print(
                f"[DOWNLOAD TRY] var={var_short}, year={year}, month={month}, "
                f"level={level}m, type={typ}",
                flush=True
            )

            temp_raw = raw_file.with_suffix(".part")
            client.retrieve(DATASET, request).download(str(temp_raw))
            temp_raw.replace(raw_file)
            print(f"[DOWNLOAD OK] {raw_file}", flush=True)

        extract_13utc(raw_file, out_file)

        sleep(2)
        return True

    except Exception as e:
        print(
            f"[FAILED] var={var_short}, year={year}, month={month}, "
            f"level={level}m, type={typ}",
            flush=True
        )
        print(str(e)[:1500], flush=True)

        if out_file.exists() and out_file.stat().st_size == 0:
            out_file.unlink()

        sleep(5)

    print(f"[GIVE UP] var={var_short}, year={year}, month={month}, level={level}m", flush=True)
    return False


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    failed = []

    for variable, var_short in VARIABLES.items():
        for year in YEARS:
            for month in MONTHS:
                for level in LEVELS:
                    ok = download_one(client, variable, var_short, year, month, level)
                    if not ok:
                        failed.append((var_short, year, month, level))

    print("\n========== CAMS CHEM SUMMARY ==========", flush=True)

    if failed:
        print("Failed items:", flush=True)
        for item in failed:
            print(item, flush=True)

        with open(LOG_DIR / "cams_chem_failed_items.txt", "w") as f:
            for var_short, year, month, level in failed:
                f.write(f"{var_short},{year},{month},{level}\n")
    else:
        print("All CAMS chemistry downloads and 13UTC extraction finished successfully.", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
