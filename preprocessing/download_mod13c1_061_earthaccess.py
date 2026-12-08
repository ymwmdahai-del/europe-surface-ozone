from pathlib import Path
import earthaccess

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = DATA_DIR / "modis_ndvi" / "raw" / "MOD13C1_061"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Login Earthdata...")
    earthaccess.login(strategy="environment", persist=False)

    print("Searching MOD13C1.061 granules for 2023-2024...")
    results = earthaccess.search_data(
        short_name="MOD13C1",
        version="061",
        temporal=("2023-01-01", "2024-12-31"),
    )

    print(f"Found {len(results)} granules")

    if len(results) == 0:
        raise SystemExit("No MOD13C1.061 granules found. Check Earthdata access or product availability.")

    print(f"Downloading to {OUT_DIR}")
    earthaccess.download(results, local_path=str(OUT_DIR))

    print("MOD13C1.061 download finished.")


if __name__ == "__main__":
    main()
