# European surface ozone reconstruction and spatial extrapolation

Analysis code for **Beyond full coverage: Towards reliable spatial extrapolation in seamless surface ozone reconstruction across land and sea**, manuscript version 7.0. The CAMS experiments use the European air-quality reanalysis as a continuous simulation reference. The observation experiment fits a separate model using TROPOMI columns and in-situ ozone measurements.

## Setup and inputs

Use Python 3.11 or 3.12 on a scientific workstation. Install the analysis dependencies with `python -m pip install -r requirements.txt`. If using CUDA, select `--device cuda` in the training commands and use an XGBoost-compatible GPU environment. Some Cartopy stages retrieve Natural Earth features. Full runs read gridded data for 2023–2024 and train 132 CAMS station-network models, so prepare the input files and storage before starting them.

- See [preprocessing](preprocessing/README.md) for acquisition helpers, the input tree, and inputs requiring preparation outside the included acquisition scripts.
- Put the preprocessed CAMS columns, CAMS surface target, ERA5, terrain and land-use information, Earth observation files and EDGAR under `data/`. Some feature extraction also requires GDAL with HDF4 support for MODIS products.
- The observational pipeline expects `data/monitorSite/EU_monitor_hourly_O3_combined.nc` and the four Sentinel-5P Level 2 product directories specified in `code/troopomiTrain/config.py`. Use the study's observation snapshot for the paper-specific checks.
- Obtain third-party inputs from their providers and follow their access conditions. The distribution contains code. It references external data, generated model files and intermediate figures by path.

## Reproduction order

Run from the repository root. Directory names follow the original scripts where they are used to resolve intermediate files.

```bash
# 1. CAMS target and 33 predictors. Build the fixed date split and shared feature cache.
python code/xgboostTrain/run_pipeline.py audit static dynamic remote samples train evaluate

# 2. Simulated station density, 44 levels over three nested placement sequences.
python code/siteDensitySimulation/run_pipeline.py --mode full --device auto
python code/inflectionPoint/accuracyPoint/analyze_accuracy_inflection.py --accuracy-only
python code/inflectionPoint/accuracyPoint/Europe/map_required_density.py
python code/inflectionPoint/accuracyPoint/Europe/analyze_actual_network.py
python code/camsSimulateTrueSite/run_pipeline.py --mode full --device auto

# 3. TROPOMI QA and station collocation, then independent observation evaluations.
python code/troopomiTrain/run_pipeline.py --mode full --stages audit,collocate
python code/troopomiTrain/train_random_imputation.py --mode full --device auto
python 'code/paper/tropomi真实站点验证实验/prepare_spatial_folds.py'
python 'code/paper/tropomi真实站点验证实验/run_real_station_validation.py'
python 'code/paper/tropomi真实站点验证实验/run_random_station_error_map.py'
python 'code/paper/tropomi真实站点验证实验/plot_random_record_station_error_map.py'

# 4. CAMS-based land-to-sea bias and calibrated distance-matched land controls.
python code/sea/trueStation/run_pipeline.py --mode full --device cpu
python code/paper/sea/figure_F_calibrated_3repeat_land_decomposition/code/run_pipeline.py --mode full --device auto
python code/paper/sea/plot_figure_g_absolute.py
```

The historical `inflectionPoint` scripts produce the per-scenario grid MAE and actual station inventory consumed downstream. The manuscript's station-density plateau uses the GCV procedure below. The baseline split uses seed `20260714` and holds out whole dates, with 525 training days, 58 validation days and 146 test days.

## Paper outputs

| Manuscript item | Source and inputs |
| --- | --- |
| Figure 2 and Table 1 | `code/camsSimulateTrueSite` provides the CAMS real-layout model and its validation mask. The observation scripts above generate held-out station predictions, metrics and maps. [Regional comparison instructions](code/paper/observation_comparison/README.md) detail the 200 km aggregation and reproduction of Spearman ρ ≈ 0.661. |
| Figure 3 and Table 2 | `code/siteDensitySimulation/code/plot_spacing_comparison.py` uses the three trained models per level and common test dates to compute and plot five representative levels (1, 7, 12, 20, 44). See this script's `--help` for MAPE output options. |
| Figure 4 | Run `python code/paper/plateau/fit_plateau.py --input code/siteDensitySimulation/outputs/metrics/density_mae_summary_full.csv --output-dir code/paper/plateau`. This produces the fitted curve and local slopes. For the plot, pass `--actual-match` with the density-match JSON containing the level (27), station count (2,129), and unrounded mean nearest-neighbour spacing from the full summary row. |
| Figure 5 | Run `plot_persistent_high_mae_top10.py` under `code/paper/解释平均站点间距下的MAE差异来源` first, then `code/paper/模型训练/plot_persistent_high_mape_top10.py`. They use 20 distance strata within each scenario, and the MAPE script compares the two high-error frequency fields. |
| Figures 6–7 and Table 3 | In `code/paper/解释平均站点间距下的MAE差异来源`, run `GAM/prepare_gam_data.py`, `SHAP_extended_factors/analyze_extended_shap.py` for the environmental fields, then `观测分组与热点环境画像/analyze_observed_profiles.py`. `曲线成因检验_20261027` contains the supplementary matching and geographic diagnostics. |
| Figure 8 | `code/sea/trueStation/evaluate_module2.py` generates the mapped residual field. `code/paper/sea/figure_F_calibrated_3repeat_land_decomposition/code` supplies the `distance_calibrated_v2` three-repeat land reference. The composition script propagates the land and ocean resampling bounds by combining interval endpoints. |

The plotting scripts regenerate scientific plots and panels from the intermediate outputs. Some presentation adjustments in the manuscript figures were assembled separately.

For a data-free date split check, run the following from the repository root before running a module's `test_pipeline.py` with `pytest`:

```bash
python -c "import sys; sys.path.insert(0, 'code/xgboostTrain'); from build_samples import create_splits, write_splits; from config import RANDOM_SEED; write_splits(create_splits(RANDOM_SEED), RANDOM_SEED)"
```

Run each experiment's tests in a separate Python process because the original experiment folders use local modules with names such as `config.py` and `common.py`.
