# Input acquisition and preparation

Run the examples below from the repository root. The scripts read and write under `data/` next to `code/`. The study uses the 2023–2024 inputs. The first two days supply lagged predictors for the 729 target dates from 3 January 2023 through 31 December 2024.

```sh
python -m pip install -r preprocessing/requirements.txt
```

## CAMS and ERA5

Configure `cdsapi` for the Atmosphere Data Store and accept the CAMS dataset terms in your own account. The CAMS download scripts request the ensemble at the ten study heights, select 13:00 UTC and save monthly NetCDF files. They use the validated reanalysis for 2023 and the interim reanalysis for 2024, matching the model input convention and Supplementary Table S1. [ADS API setup](https://ads.atmosphere.copernicus.eu/how-to-api) · [CAMS European air quality reanalyses](https://ads.atmosphere.copernicus.eu/datasets/cams-europe-air-quality-reanalyses)

```sh
python preprocessing/download_extract_cams_o3_2023_2024.py
python preprocessing/download_extract_cams_chem_2023_2024.py
python preprocessing/download_one_era5_arco_13utc_2023_2024.py t2m
```

Repeat the last command for `d2m`, `sp`, `ssrdc`, `u10` and `v10`. The script retrieves the six ERA5 fields from the Google ARCO mirror. Model preprocessing interpolates each field to the CAMS grid. [ARCO ERA5](https://github.com/google-research/arco-era5)

The ozone profile integrator expects one local NetCDF per day in `data/era5/era5_tropopause_direct_height/processed/`, named `era5_tropopause_direct_height_europe_13utc_YYYY_MM_DD.nc`. It reads `wmo_1st_z` and `zs` in km on `time`, `lat` and `lon`, calculates the difference in metres and interpolates to the CAMS grid. The exact daily subset preparation script was unavailable for this archive. [Jülich ERA5 tropopause v2 years](https://datapub.fz-juelich.de/slcs/tropopause/data/v2/era5/)

```sh
python preprocessing/integrate_cams_o3_tropospheric_column.py --check-only
python preprocessing/integrate_cams_o3_tropospheric_column.py
```

The O₃ integrator writes `data/processed_data/cams_o3_integral/`. The recorded source includes download code for the CO, NO₂ and HCHO profiles and the O₃ integrator. For the full baseline preprocessing, also supply the prepared CO, NO₂ and HCHO daily columns from the study in `data/processed_data/cams_{co,no2,hcho}_integral/`. The model expects `cams_SPECIES_tropospheric_column_europe_13utc_YYYY_MM_DD.nc` files containing `SPECIES_column_du` on the CAMS grid. See `CAMS_COLUMNS` in [the model configuration](../code/xgboostTrain/config.py).

## Static, vegetation and night-light inputs

```sh
python preprocessing/download_static_features.py dem
python preprocessing/download_static_features.py worldcover
python preprocessing/download_static_features.py worldpop
python preprocessing/download_mod13c1_061_earthaccess.py
python preprocessing/download_vnp46a2_europe_tiles_full.py
```

The first three commands retrieve Copernicus DEM GLO-30, ESA WorldCover 2021 v200 and WorldPop R2025A constrained population grids. The last two require an approved NASA Earthdata Login. Set `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` in your session before running them. Data aggregation and quality filtering are implemented in `code/xgboostTrain/preprocess_static.py` and `code/xgboostTrain/preprocess_remote_sensing.py`. [Copernicus DEM](https://planetarycomputer.microsoft.com/dataset/cop-dem-glo-30) · [ESA WorldCover](https://planetarycomputer.microsoft.com/dataset/esa-worldcover) · [WorldPop](https://hub.worldpop.org/geodata/listing?id=137) · [MOD13C1.061](https://doi.org/10.5067/MODIS/MOD13C1.061) · [VNP46A2.002](https://doi.org/10.5067/VIIRS/VNP46A2.002)

## Ground observations and TROPOMI

For the observation models, place the final combined study file at `data/monitorSite/EU_monitor_hourly_O3_combined.nc`. The archived source includes the Italian supplements below. Rebuilding from source additionally requires the base EEA Europe NetCDF, the Italian EEA hourly extracts and metadata, and the EBAS archive contents. The commands show the supplement interface and do not establish the exact provenance of an existing combined NetCDF. [EEA air quality download service](https://aqportal.discomap.eea.europa.eu/download-data/) · [EBAS](https://ebas-data.nilu.no/)

```sh
python preprocessing/merge_eea_italy_o3_history.py --help
python preprocessing/download_ebas_italy_all_years.py
python preprocessing/supplement_ebas_o3.py --help
```

Review the EBAS data policy before running its download script. Extract the downloaded NASA Ames archive into `data/monitorSite/ebas_italy_all_years/` or pass the extraction directory with `--ebas-dir`.

Obtain the Sentinel-5P Level 2 granules for the study region and dates. Use the OFFL processor versions and the limited RPRO 2.6.0 granules for CO and NO₂ documented in Supplementary Table S2. The exact granule manifest is required to reproduce the original input selection. Use the following product-to-folder mapping. [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) · [TROPOMI products](https://www.tropomi.eu/data-products)

| Product | Folder under `data/tropomi/` |
| --- | --- |
| `L2__O3__PR` | `europe_o3_profiles` |
| `L2__CO____` | `co` |
| `L2__NO2___` | `no2` |
| `L2__HCHO__` | `hcho` |

The collocation implementation is in `code/troopomiTrain/`. The environmental analysis additionally requires the 2022 EDGAR v8.1 total-sector NOₓ grid and the Natural Earth boundary layers listed in Supplementary Table S3. [EDGAR NOₓ grid](https://edgar.jrc.ec.europa.eu/gallery?release=v81_AP&sector=TOTALS&substance=NOx) · [Natural Earth vectors](https://www.naturalearthdata.com/downloads/)
