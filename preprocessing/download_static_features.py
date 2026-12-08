"""Acquire DEM, 2021 WorldCover and 2023–2024 WorldPop inputs."""
import argparse
import time
from pathlib import Path
from typing import List

import planetary_computer
import requests
from pystac_client import Client
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BBOX = [-25.0, 30.0, 45.0, 72.0]
YEARS = [2023, 2024]


def download_file(url: str, target: Path, retries: int = 5):
    if target.exists() and target.stat().st_size > 0:
        print(f"[SKIP] exists: {target}", flush=True)
        return

    tmp = target.with_suffix(target.suffix + ".part")

    for attempt in range(1, retries + 1):
        if tmp.exists():
            tmp.unlink()

        try:
            print(f"           -> {target}", flush=True)
            print(f"[ATTEMPT] {attempt}/{retries}", flush=True)

            with requests.get(url, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))

                with open(tmp, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=target.name[:40],
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))

            tmp.rename(target)
            print(f"[OK] {target}", flush=True)
            return

        except (requests.RequestException, OSError) as exc:
            print(f"[WARN] {target.name}: {type(exc).__name__} on attempt {attempt}/{retries}", flush=True)
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise RuntimeError(f"Download failed for {target.name}") from None
            time.sleep(30 * attempt)


def safe_name(s: str) -> str:
    return (
        s.replace("/", "_")
        .replace(":", "_")
        .replace(" ", "_")
        .replace("?", "_")
        .replace("&", "_")
    )


# ========================
# 1. Planetary Computer: DEM / WorldCover
# ========================
def download_planetary_collection(collection_id: str, out_dir: Path, asset_priority: List[str], name_prefix: str):
    """
    从 Microsoft Planetary Computer STAC 下载 bbox 覆盖到的 COG tiles。
    不做拼接，只下载原始 tiles。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n========== {name_prefix}: {collection_id} ==========", flush=True)

    catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    query = {"datetime": "2021-01-01/2021-12-31"} if collection_id == "esa-worldcover" else {}
    search = catalog.search(collections=[collection_id], bbox=BBOX, **query)
    items = list(search.items())

    print(f"[INFO] found {len(items)} STAC items for {collection_id}", flush=True)

    if not items:
        raise RuntimeError(f"No tiles found for {collection_id}")

    failures = []

    for item in items:
        signed = planetary_computer.sign(item)

        asset_key = None
        for k in asset_priority:
            if k in signed.assets:
                asset_key = k
                break

        if asset_key is None:
            # 兜底：选择第一个看起来像影像的 asset
            for k, a in signed.assets.items():
                href = a.href.lower()
                if href.endswith(".tif") or href.endswith(".tiff"):
                    asset_key = k
                    break

        if asset_key is None:
            failures.append(item.id)
            continue

        href = signed.assets[asset_key].href
        target = out_dir / f"{safe_name(name_prefix)}_{safe_name(item.id)}_{asset_key}.tif"

        try:
            download_file(href, target)
        except RuntimeError:
            failures.append(item.id)

    if failures:
        raise RuntimeError(f"Missing or unreadable {collection_id} tiles: {failures}")


def download_worldpop_1km():
    print("\n========== WorldPop population global 1km ==========", flush=True)

    out_dir = DATA_DIR / "worldpop_population" / "raw" / "global_1km"
    out_dir.mkdir(parents=True, exist_ok=True)

    for year in YEARS:
        filename = f"global_pop_{year}_CN_1km_R2025A_UA_v1.tif"
        target = out_dir / filename
        url = (
            "https://data.worldpop.org/GIS/Population/Global_2015_2030/"
            f"R2025A/{year}/0_Mosaicked/v1/1km_ua/constrained/{filename}"
        )

        download_file(url, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("dem", "worldcover", "worldpop"))
    args = parser.parse_args()
    if args.product == "dem":
        download_planetary_collection(
            "cop-dem-glo-30", DATA_DIR / "static_dem_copernicus_glo30" / "raw", ["data"], "cop_dem_glo30"
        )
    elif args.product == "worldcover":
        download_planetary_collection(
            "esa-worldcover", DATA_DIR / "static_worldcover_esa2021" / "raw", ["map"], "esa_worldcover_2021_v200"
        )
    else:
        download_worldpop_1km()


if __name__ == "__main__":
    main()
