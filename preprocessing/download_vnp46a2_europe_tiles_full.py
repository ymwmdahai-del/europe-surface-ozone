from pathlib import Path
from datetime import date, timedelta
import re
import earthaccess

# =========================
# VNP46A2 Europe tile full download
# Time: 2023-01-01 to 2024-12-31
# Area: Europe bbox roughly lon -25 to 45, lat 30 to 72
# Method: search daily global granules, then select Europe h/v tiles
# =========================

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = DATA_DIR / "viirs_ntl" / "raw" / "VNP46A2_EuropeTiles"
LOG_DIR = DATA_DIR / "viirs_ntl" / "logs"

START_DATE = date(2023, 1, 1)
END_DATE = date(2024, 12, 31)

SHORT_NAME = "VNP46A2"
VERSION = "2"

# Europe approximate tiles.
# h15-h22 covers lon about -30 to 50.
# v01-v06 covers lat about 20 to 80, slightly larger than Europe to avoid edge loss.
H_RANGE = range(15, 23)   # h15 ... h22
V_RANGE = range(1, 7)     # v01 ... v06

TARGET_TILES = {f"h{h:02d}v{v:02d}" for h in H_RANGE for v in V_RANGE}

# Full download switch
DRY_RUN = False

# Set to a small number only for testing. None means full.
MAX_GRANULES_PER_DAY = None


def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def granule_text(granule):
    return str(granule)


def get_tile_id(granule):
    text = granule_text(granule)
    m = re.search(r"h\d{2}v\d{2}", text)
    return m.group(0) if m else None


def get_filename(granule):
    text = granule_text(granule)

    # Example:
    # VNP46A2.A2022365.h11v09.002.2025135012224.h5
    m = re.search(r"(VNP46A2\.A\d{7}\.h\d{2}v\d{2}\.002\.\d+\.h5)", text)
    if m:
        return m.group(1)

    # Fallback: try any .h5 filename containing VNP46A2
    m = re.search(r"(VNP46A2[^'\"]+?\.h5)", text)
    if m:
        return m.group(1).split("/")[-1]

    return None


def already_downloaded(granule):
    filename = get_filename(granule)
    if filename is None:
        return False
    return (OUT_DIR / filename).exists() and (OUT_DIR / filename).stat().st_size > 0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print("========== VNP46A2 EUROPE TILES FULL DOWNLOAD ==========", flush=True)
    print(f"Output: {OUT_DIR}", flush=True)
    print(f"Date range: {START_DATE} to {END_DATE}", flush=True)
    print(f"Target tiles: {sorted(TARGET_TILES)}", flush=True)
    print(f"Target tiles per day: {len(TARGET_TILES)}", flush=True)
    print(f"DRY_RUN = {DRY_RUN}", flush=True)

    print("Login Earthdata...", flush=True)
    earthaccess.login(strategy="environment", persist=False)

    failed_days = []
    total_selected = 0
    total_missing = 0

    for d in daterange(START_DATE, END_DATE):
        ds = d.isoformat()
        print(f"\n========== {ds} ==========", flush=True)

        try:
            results = earthaccess.search_data(
                short_name=SHORT_NAME,
                version=VERSION,
                temporal=(ds, ds),
            )
        except Exception as e:
            print(f"[SEARCH FAILED] {ds}: {e}", flush=True)
            failed_days.append(ds)
            continue

        print(f"[SEARCH] global granules found: {len(results)}", flush=True)

        selected = []
        for g in results:
            tile = get_tile_id(g)
            if tile in TARGET_TILES:
                selected.append(g)

        selected = sorted(selected, key=lambda x: granule_text(x))

        if MAX_GRANULES_PER_DAY is not None:
            selected = selected[:MAX_GRANULES_PER_DAY]

        missing = [g for g in selected if not already_downloaded(g)]

        print(f"[SELECT] Europe tile granules: {len(selected)}", flush=True)
        print(f"[SKIP] already downloaded: {len(selected) - len(missing)}", flush=True)
        print(f"[TODO] missing granules: {len(missing)}", flush=True)

        total_selected += len(selected)
        total_missing += len(missing)

        if DRY_RUN:
            for g in selected[:5]:
                print("[DRY]", get_tile_id(g), get_filename(g), flush=True)
            continue

        if not missing:
            print(f"[DONE] {ds}, nothing to download", flush=True)
            continue

        try:
            earthaccess.download(missing, local_path=str(OUT_DIR))
            print(f"[DONE] {ds}", flush=True)
        except Exception as e:
            print(f"[DOWNLOAD FAILED] {ds}: {e}", flush=True)
            failed_days.append(ds)

    print("\n========== SUMMARY ==========", flush=True)
    print(f"Total selected granules: {total_selected}", flush=True)
    print(f"Total missing granules at start of each day: {total_missing}", flush=True)

    if failed_days:
        failed_file = LOG_DIR / "vnp46a2_failed_days.txt"
        failed_file.write_text("\n".join(failed_days) + "\n", encoding="utf-8")
        print(f"Failed days saved to: {failed_file}", flush=True)
    else:
        print("No failed days.", flush=True)

    print("VNP46A2 Europe tile full download finished.", flush=True)


if __name__ == "__main__":
    main()
