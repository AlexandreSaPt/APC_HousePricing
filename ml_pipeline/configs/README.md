# Config files

This folder holds the JSON settings for the pipeline.

- `pipeline_config.json` holds the data, split, and output settings.
- `imputer_config.json` holds the imputer settings.
- Every other `*_config.json` file holds one model: its class and its parameter grid.

`pipeline_config.json` and `imputer_config.json` are read by `load_config()` and `load_imputer_config()` in `ml_pipeline/data.py`.

```text
pipeline_config.json ──► data load and split, feature columns, selection metric,
                         top_n_params, cv_folds, saved_models_dir, results_dir
imputer_config.json ──► default imputer per column, imputer sweep
rf_config.json ───────► RandomForest model sweep
xgb_config.json ──────► XGBoost model sweep
```

The model sweep reads every `*_config.json` file in this folder, except
`pipeline_config.json` and `imputer_config.json`.

## `pipeline_config.json`

### Data

| Parameter | Meaning |
| --- | --- |
| `data_path` | Path to the input CSV, from the project root. |
| `target` | Name of the target column to predict. |
| `price_limit` | Drop rows with a target value above this number. `null` means no limit. Rows with a missing target are always dropped. Applied after cleaning. |
| `drop_columns` | List of columns to drop from the features before the split. |
| `cleaning` | Optional data cleaning rules. Applied after `drop_columns` and before the split. See below. |
| `sample_rows` | Use a random subset of this many rows. `null` uses all rows. Small values are for quick pipeline tests, not for real results. |
| `num_cols` | Numeric columns. Each one is imputed, then scaled. |
| `cat_cols` | Categorical columns. Each one is one-hot encoded. |
| `derived_columns` | Columns the pipeline builds from other columns. List of `{"column", "formula"}` rules. Formulas use column names, numbers and `+ - * /` only. Each derived column must be in `num_cols` or `cat_cols`; a numeric one also needs an entry in `imputer_config.json`. Input columns must exist in the CSV. Do not use the target in a formula. If the CSV has the same column, list it in `drop_columns` so the pipeline builds it fresh. |

### Data cleaning

`cleaning` is optional. All keys are optional. Missing keys mean no cleaning.

| Key | Meaning |
| --- | --- |
| `max_values` | Object of `column: max`. Drops rows where the column is above the max. Keeps NaN. |
| `price_per_area` | Object with `area_column`, `min`, `max`. Drops rows where `target / area_column` is outside the range. Keeps rows with a missing area. |
| `to_nan` | List of rules that set bad values to NaN instead of dropping the row. A rule has `column` and one or more of `min` (values below become NaN), `max` (values above become NaN), `less_than_column` (values below another column become NaN). |
| `drop_exact_duplicates` | If `true`, drops rows that are exact copies in every column. |
| `median_price_for_feature_duplicates` | If `true`, groups rows with the same feature values and keeps one row with the median target. This stops the same property from appearing in both train and test. |

### Split and cross-validation

Rows are split three ways: train, validation, and test.

- The validation set is used for the model sweeps.
- The train set is used for the K-fold cross-validation in the joint search.
- The test set is scored once at the end, for the final report only.

| Parameter | Meaning |
| --- | --- |
| `test_size` | Part of the rows used as test set. A number between 0 and 1, for example `0.2` is 20%. |
| `validation_size` | Part of the rows used as validation set. A number between 0 and 1. |
| `cv_folds` | Number of folds for the cross-validation on the train set. |
| `random_state` | Seed for the data split, cross-validation shuffle, and model randomness. The same seed gives the same split and the same results. |
| `split_file` | Path to the saved train/validation/test split, from the project root. The split is created on the first run and reused when the config and data are unchanged. Changing `sample_rows`, `cleaning`, or the CSV regenerates it. |

### Selection and output

| Parameter | Meaning |
| --- | --- |
| `selection_metric` | Metric used to compare candidates and pick the best. Options: `mae`, `rmse`, `r2`, `mape_pct`. Lower is better except for `r2`, where higher is better. |
| `top_n_params` | How many best parameter sets per model, from the validation sweep, go to the joint search. |
| `saved_models_dir` | Output folder for the trained model files (`.joblib`), from the project root. |
| `results_dir` | Output folder for the result files (`.csv` and `.json`), from the project root. |

## `imputer_config.json`

Imputer names: `median`, `mean`, `keep_nan`.

- `median`: fill NaN with the column median.
- `mean`: fill NaN with the column mean.
- `keep_nan`: keep NaN values as they are.

An imputer that fills NaN also adds a 0/1 marker column `<col>_imputed` to the features. `keep_nan` adds no marker.

| Parameter | Meaning |
| --- | --- |
| `imputers` | Default imputer for each numeric column. Each `num_cols` column needs an entry. The model sweeps use these defaults. Columns outside `imputer_sweep` keep them in the joint sweep too. |
| `imputer_sweep` | Columns tested by the joint sweep, and the candidate imputers for each column. The joint sweep tries the full grid: every candidate for every swept column, combined with each other. |

## Model config files (`*_config.json`)

Each `*_config.json` model file has these keys:

| Parameter | Meaning |
| --- | --- |
| `model` | Model class. Format: `module.path:ClassName`. |
| `name` (optional) | Model name used in file names. Defaults to the file name without `_config.json`. |
| `params` | Fixed parameters for every run of the model sweep. Empty `{}` keeps the model defaults. |
| `sweep` | Grid of parameters to try. The sweep tries every combination of the listed values. Each combination starts from `params`. |

Linear model configs (`linear_regression`, `ridge`, `lasso`) also use these keys inside `params`:

| Key | Meaning |
| --- | --- |
| `nan_fill` | SimpleImputer strategy for NaN left by a `keep_nan` imputer. `null` adds no fill. |
| `target_transform` | Target transform: `none`, `log1p`, or `log`. Predictions and metrics stay in EUR. |
