# Results

This folder holds the result files written by `run_pipeline.py`.
The trained model files (`.joblib`) are in `ml_pipeline/saved_models/`.

All metrics are computed by `ml_pipeline/metrics.py`: `mae`, `rmse`, `r2`, and `mape_pct`.

```text
Step 1: model sweeps (train → validation)
  │  writes  <name>_sweep_results.csv
  │          <name>_top_params.json
  │  gives   top N params per model
  ▼
Step 2: joint sweep (K-fold CV on train)
  │  writes  joint_sweep_results.csv
  │  gives   best params + full imputer mapping per model
  ▼
Step 3: final report (fit on train, score on test once)
     writes  final_results.csv
             saved_models/<name>_best.joblib
```

## Step 1: model sweeps

These files come from trying every parameter set in each model config (`rf_config.json`, `xgb_config.json`), on the train set and scored on the validation set, with the default imputers from `imputer_config.json`.

| File | Content |
| --- | --- |
| `<name>_sweep_results.csv` | One row per parameter set, with its parameter values and the validation metrics. |
| `<name>_top_params.json` | The top `top_n_params` parameter sets for that model, ranked by `selection_metric`. |

## Step 2: joint sweep

This file comes from testing each top parameter set with each imputer combo, by K-fold cross-validation on the train set. The imputer combos are the full grid over `imputer_sweep`: every candidate for every swept column, combined with each other.

| File | Content |
| --- | --- |
| `joint_sweep_results.csv` | One row per model, parameter set, and imputer combo. Columns: `model`, `params` (JSON text), `imputers` (JSON text, the full mapping of numeric column to imputer), the mean fold scores `cv_mae`, `cv_rmse`, `cv_r2`, `cv_mape_pct`, and `fold_scores` (JSON text, the score list per fold). Binary flags are not part of `imputers`: they always use the fixed `binary_imputer` from `imputer_config.json`, which is stored in the saved model. |

## Step 3: final report

This file comes from fitting the best config of each model on the train set and scoring it once on the test set.

| File | Content |
| --- | --- |
| `final_results.csv` | One row per model. Columns: `model`, `params` (JSON text), `imputers` (JSON text, the full mapping of numeric column to imputer), `cv_<metric>` (the mean CV score that selected this config), and `test_mae`, `test_rmse`, `test_r2`, `test_mape_pct` (the test scores). |

The test scores are for the report only. They are not used to choose any config.

With `--model`, the files hold only the selected models. Files of other models from an older run stay in the folder until they are overwritten.
