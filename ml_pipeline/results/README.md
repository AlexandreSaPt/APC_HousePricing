# Results

This folder holds the result files written by `run_pipeline.py`. Each dataset
writes to its own folder: `ml_pipeline/results/porto/` and
`ml_pipeline/results/madrid/`. The trained model files (`.joblib`) are in
`ml_pipeline/saved_models/porto/` and `ml_pipeline/saved_models/madrid/`.

Run one dataset with `--dataset` (default `porto`):

```text
python -m ml_pipeline.run_pipeline --dataset porto
python -m ml_pipeline.run_pipeline --dataset madrid
```

The files below are inside the selected dataset's result folder. The dataset
config sets `results_dir`, `saved_models_dir`, and `split_file`, so a run for
one dataset does not touch the other dataset's files.

All metrics are computed by `ml_pipeline/metrics.py`: `mae`, `rmse`, `rmsle`, `r2`, and `mape_pct`. `rmsle` is the RMSE between the log of the true prices and the log of the predictions; predictions below 0 are set to 0 before the log.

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
  │  writes  final_results.csv
  │          saved_models/<name>_best.joblib
  ▼
Step 4: fusion (K-fold CV on train picks weights, score on test once)
     writes  fusion_sweep_results.csv
             fusion_results.csv
             saved_models/fusion_best.joblib
```

## Step 1: model sweeps

These files come from trying every parameter set in each model config (`configs/models/*.json`, plus any dataset override), on the train set and scored on the validation set, with the default imputers from the dataset `imputer_config.json`.

| File | Content |
| --- | --- |
| `<name>_sweep_results.csv` | One row per parameter set, with its parameter values and the validation metrics. |
| `<name>_top_params.json` | The top `top_n_params` parameter sets for that model, ranked by `selection_metric`. |

## Step 2: joint sweep

This file comes from testing each top parameter set with each imputer combo, by K-fold cross-validation on the train set. The imputer combos are the full grid over `imputer_sweep`: every candidate for every swept column, combined with each other.

| File | Content |
| --- | --- |
| `joint_sweep_results.csv` | One row per model, parameter set, and imputer combo. Columns: `model`, `params` (JSON text), `imputers` (JSON text, the full mapping of numeric column to imputer), the mean fold scores `cv_mae`, `cv_rmse`, `cv_rmsle`, `cv_r2`, `cv_mape_pct`, and `fold_scores` (JSON text, the score list per fold). Binary flags are not part of `imputers`: they always use the fixed `binary_imputer` from `imputer_config.json`, which is stored in the saved model. |

## Step 3: final report

This file comes from fitting the best config of each model on the train set and scoring it once on the test set.

| File | Content |
| --- | --- |
| `final_results.csv` | One row per model. Columns: `model`, `params` (JSON text), `imputers` (JSON text, the full mapping of numeric column to imputer), `cv_<metric>` (the mean CV score that selected this config), and `test_mae`, `test_rmse`, `test_rmsle`, `test_r2`, `test_mape_pct` (the test scores). |

The test scores are for the report only. They are not used to choose any config.

## Step 4: fusion

Fusion runs after Step 3 when `fusion` is set in `pipeline_config.json`. It combines the tuned models with a weighted average. Each group is averaged first (the `linear` group is the mean of `linear_regression`, `ridge`, and `lasso`), then the groups are combined. Weights are chosen by K-fold cross-validation on the train set with `selection_metric`. The test set is used once for the fused model report, not to pick the weights.

| File | Content |
| --- | --- |
| `fusion_sweep_results.csv` | One row per weight combination, sorted by `selection_metric`. Columns: `w_<group>` and `cv_mae`, `cv_rmse`, `cv_rmsle`, `cv_r2`, `cv_mape_pct`. |
| `fusion_results.csv` | One row for the best weights: `model`, `groups` (JSON), `weights` (JSON), `cv_<metric>`, and `test_mae`, `test_rmse`, `test_rmsle`, `test_r2`, `test_mape_pct`. |

The fused model is saved in the dataset `saved_models_dir` as `fusion_best.joblib` and can be loaded with `load_fusion()` from `ml_pipeline/models/fusion_model.py`. If a needed `<name>_best.joblib` is missing (for example after `--model` runs only some models), fusion is skipped with a message.

With `--model`, the model files hold only the selected models. Files of other models from an older run stay in the folder until they are overwritten.
