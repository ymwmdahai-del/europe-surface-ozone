# CAMS and observed error comparison

This analysis reproduces the regional rank correlation between persistent high CAMS MAE and ozone reconstruction errors at held-out monitoring stations. Run the commands from the repository root with the study's processed data and full experiment outputs.

1. Run the baseline CAMS preprocessing and real-layout simulation. Keep the processed feature cache and baseline date split in their configured locations. The `camsSimulateTrueSite` configuration resolves `test_period_spatial_fields_full.nc`, `station_to_cams_grid.csv`, `model_metadata_full.json`, and `real_site_xgboost_full.json` from the simulation directories.
2. Build `persistent_high_error_frequency_top10.nc` from the 132 simulated station networks. Use the MAE-frequency output on the same latitude and longitude grid as the CAMS simulation.
3. Run the TROPOMI station collocation and observation validation. Pass the directory containing `spatial_fold_assignment.csv`, `random_record_test_predictions.csv.gz`, `random_whole_station_predictions.csv.gz`, and `spatial_cv_predictions.csv.gz`. The observation scripts that write these files are `prepare_spatial_folds.py`, `plot_random_record_station_error_map.py`, `run_random_station_error_map.py`, and `run_real_station_validation.py`, respectively.

```bash
python code/paper/observation_comparison/extract_grid_day.py \
  --cams-code-dir code/camsSimulateTrueSite \
  --station-tables /path/to/observation/outputs/tables \
  --frequency-file /path/to/persistent_high_error_frequency_top10.nc \
  --output outputs/observation_comparison/matched_grid_days.csv

python code/paper/observation_comparison/compare_spatial_errors.py \
  --input outputs/observation_comparison/matched_grid_days.csv \
  --output-dir outputs/observation_comparison
```

To locate the reported result in `regional_metrics.csv`, select `sample=held_out_ge10`, `source=frequency`, `target=whole`, `km=200`, and zero offsets. The analysis averages station errors within each grid cell and date, retains cells with at least 10 matched test dates and valid predictions from both holdout designs, then averages cells within each EPSG:3035 block with at least four cells. The manuscript reports 1,612 cells in 106 blocks and Spearman ρ = 0.661 after rounding. The scripts include checks for the study dataset and will reject mismatched inputs.
