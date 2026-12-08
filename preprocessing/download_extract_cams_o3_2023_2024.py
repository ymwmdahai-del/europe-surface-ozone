import cdsapi
from pathlib import Path
from time import sleep
import xarray as xr
import zipfile
import tempfile

DATASET = "cams-europe-air-quality-reanalyses"

YEARS = [2023, 2024]
MONTHS = [f"{m:02d}" for m in range(1, 13)]

LEVELS = ["0", "50", "100", "250", "500", "750", "1000", "2000", "3000", "5000"]

PRODUCT_BY_YEAR = {2023: "validated_reanalysis", 2024: "interim_reanalysis"}

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CAMS_DIR = DATA_DIR / "cams"
LOG_DIR = CAMS_DIR / "logs"
RAW_DIR = CAMS_DIR / "cams_europe_o3" / "raw"
OUT_DIR = CAMS_DIR / "cams_europe_o3" / "cams_O3"
FAILED_FILE = LOG_DIR / "failed_items.txt"



def find_time_name(ds):
    for name in ["time", "valid_time"]:
        if name in ds.coords:
            return name
    raise ValueError(f"No time coordinate found. coords={list(ds.coords)}")


def open_dataset_safely(path):
    """
    CAMS 有时下载下来是 zip，但我们保存成了 .nc。
    这个函数会自动判断：
    1. 如果是真 NetCDF，直接打开；
    2. 如果是 zip，先解压，再打开里面的 .nc 文件。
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

        # load() 很重要：如果原文件是 zip 解压出来的临时文件，要先把数据读进内存再关闭临时目录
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


def download_one(client, year, month, level):
    typ = PRODUCT_BY_YEAR[year]
    raw_file = RAW_DIR / f"cams_europe_o3_{typ}_{year}_{month}_level{level}m.nc"
    out_file = OUT_DIR / f"cams_europe_o3_{typ}_{year}_{month}_level{level}m_13UTC.nc"

    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"[SKIP] already processed: {out_file}", flush=True)
        return True

    request = {
        "variable": ["ozone"],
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

            print(f"[DOWNLOAD TRY] year={year}, month={month}, level={level}m, type={typ}", flush=True)
            temp_raw = raw_file.with_suffix(".part")
            client.retrieve(DATASET, request).download(str(temp_raw))
            temp_raw.replace(raw_file)
            print(f"[DOWNLOAD OK] {raw_file}", flush=True)

        extract_13utc(raw_file, out_file)

        sleep(2)
        return True

    except Exception as e:
        print(f"[FAILED] year={year}, month={month}, level={level}m, type={typ}", flush=True)
        print(str(e)[:1500], flush=True)

        if out_file.exists() and out_file.stat().st_size == 0:
            out_file.unlink()

        sleep(5)

    print(f"[GIVE UP] year={year}, month={month}, level={level}m", flush=True)
    return False


def main():
    for path in (RAW_DIR, OUT_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    failed = []

    for year in YEARS:
        for month in MONTHS:
            for level in LEVELS:
                ok = download_one(client, year, month, level)
                if not ok:
                    failed.append((year, month, level))

    print("\n========== SUMMARY ==========", flush=True)

    if failed:
        print("Failed items:", flush=True)
        for item in failed:
            print(item, flush=True)

        with open(FAILED_FILE, "w") as f:
            for year, month, level in failed:
                f.write(f"{year},{month},{level}\n")
    else:
        if FAILED_FILE.exists():
            FAILED_FILE.unlink()
        print("All downloads and 13UTC extraction finished successfully.", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
