# Results

This folder holds the result files written by `run_pipeline.py`.
The trained model files (`.joblib`) are in `ml_pipeline/saved_models/`.

All metrics are computed by `ml_pipeline/metrics.py`: `mae`, `rmse`, `r2`, and `mape_pct`.

```text
Step 1: greedy imputers (train → validation)
  │  writes  imputer_sweep_results.csv
  │          chosen_imputers.json
  │  gives   chosen imputer per column
  ▼
Step 2: model sweeps (train → validation)
  │  writes  <name>_sweep_results.csv
  │          <name>_top_params.json
  │  gives   top N params per model
  ▼
Step 3: joint sweep (K-fold CV on train)
  │  writes  joint_sweep_results.csv
  │  gives   best params + imputer combo per model
  ▼
Step 4: final report (fit on train, score on test once)
     writes  final_results.csv
             saved_models/<name>_best.joblib
```

## Step 1: greedy imputer step

These files come from testing each candidate imputer for each column in `imputer_sweep`, with a fixed model (`imputer_selection` in `imputer_config.json`), on the train set and scored on the validation set.

| File | Content |
| --- | --- |
| `imputer_sweep_results.csv` | One row per column and candidate imputer, with the validation metrics `mae`, `rmse`, `r2`, `mape_pct`. |
| `chosen_imputers.json` | The best imputer for every numeric column. Columns outside `imputer_sweep` keep their default from `imputer_config.json`. |

## Step 2: model sweeps

These files come from trying every parameter set in each model config (`rf_config.json`, `xgb_config.json`), on the train set and scored on the validation set, with the chosen imputers.

| File | Content |
| --- | --- |
| `<name>_sweep_results.csv` | One row per parameter set, with its parameter values and the validation metrics. |
| `<name>_top_params.json` | The top `top_n_params` parameter sets for that model, ranked by `selection_metric`. |

## Step 3: joint sweep

This file comes from testing each top parameter set with each imputer combo, by K-fold cross-validation on the train set.

| File | Content |
| --- | --- |
| `joint_sweep_results.csv` | One row per model, parameter set, and imputer combo. Columns: `model`, `params` (JSON text), `imputers` (JSON text, only the columns in `imputer_sweep`), the mean fold scores `cv_mae`, `cv_rmse`, `cv_r2`, `cv_mape_pct`, and `fold_scores` (JSON text, the score list per fold). |

## Step 4: final report

This file comes from fitting the best config of each model on the train set and scoring it once on the test set.

| File | Content |
| --- | --- |
| `final_results.csv` | One row per model. Columns: `model`, `params` (JSON text), `imputers` (JSON text, the columns that changed from the chosen imputers), `cv_<metric>` (the mean CV score that selected this config), and `test_mae`, `test_rmse`, `test_r2`, `test_mape_pct` (the test scores). |

The test scores are for the report only. They are not used to choose any config.

With `--model`, the files hold only the selected models. Files of other models from an older run stay in the folder until they are overwritten.
