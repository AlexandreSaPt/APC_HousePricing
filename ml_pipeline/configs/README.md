# Config files

This folder holds the JSON settings for the pipeline. Each dataset has its
own folder, and both datasets share the model configs.

```text
configs/
├── models/                      # shared model configs
│   ├── lasso_config.json
│   ├── linear_regression_config.json
│   ├── nearest_neighbours_config.json
│   ├── rf_config.json
│   ├── ridge_config.json
│   └── xgb_config.json
└── datasets/
    ├── porto/
    │   ├── pipeline_config.json
    │   └── imputer_config.json
    └── madrid/
        ├── pipeline_config.json
        ├── imputer_config.json
        └── models/              # optional overrides for this dataset
```

- `configs/datasets/<name>/pipeline_config.json` holds the data, split,
  feature, and output settings for one dataset.
- `configs/datasets/<name>/imputer_config.json` holds the imputer settings for
  that dataset.
- `configs/models/*_config.json` holds one model each: its class and parameter
  grid. Both datasets use these files.
- Optional `configs/datasets/<name>/models/<file>_config.json` replaces the
  shared file with the same name for that dataset. Extra files add a model only
  to that dataset.

Select the dataset with `--dataset` (default `porto`):

```text
python -m ml_pipeline.run_pipeline --dataset porto
python -m ml_pipeline.run_pipeline --dataset madrid
```

To run only fusion with the saved models, add `--fusion-only`. It skips the
model sweeps, the joint sweep, and the final fits, and cannot be combined with
`--model`:

```text
python -m ml_pipeline.run_pipeline --dataset porto --fusion-only
```

An unknown dataset name stops the run with an error that lists the available
datasets. The paths in each dataset config (`split_file`, `saved_models_dir`,
`results_dir`, `cleaned_data_path`) keep the two datasets separate.

## Dataset `pipeline_config.json`

### Data

| Parameter | Meaning |
| --- | --- |
| `data_path` | Path to the input CSV, from the project root. Defaults to the parser output `data/idealista_w_all_features.csv`. |
| `merge` | Optional object with `path`, `on`, and `columns`. Reads columns from another CSV and joins them by `on` before cleaning. Used to add the existing coordinates from `data/idealista_geocoded.csv` without rerunning geocoding. |
| `cleaned_data_path` | Path where the cleaned, merged dataset is saved before `sample_rows` and the split. Set to `null` to skip saving. Defaults to `data/dataset_trabalhado.csv`. |
| `target` | Name of the target column to predict. |
| `price_limit` | Drop rows with a target value above this number. `null` means no limit. Rows with a missing target are always dropped. Applied after cleaning. |
| `drop_columns` | List of metadata columns to drop after the `id`, `allowed_values`, and `target_numeric` cleaning rules, and before feature validation. |
| `cleaning` | Optional data cleaning rules. Applied before the split. See below. |
| `sample_rows` | Use a random subset of this many rows. `null` uses all rows. Small values are for quick pipeline tests, not for real results. |
| `num_cols` | Numeric columns. Each one is imputed, then scaled. |
| `cat_cols` | Categorical columns. Each one is one-hot encoded. |
| `derived_columns` | Columns the pipeline builds from other columns. List of `{"column", "formula"}` rules. Formulas use column names, numbers and `+ - * /` only. Each derived column must be in `num_cols` or `cat_cols`; a numeric one also needs an entry in `imputer_config.json`. Input columns must exist in the CSV. Do not use the target in a formula. If the CSV has the same column, list it in `drop_columns` so the pipeline builds it fresh. |

### Data cleaning

`cleaning` is optional. All keys are optional. Missing keys mean no cleaning.
The rules run in the order shown below. Row filters drop rows. Rules with
`invalid` or `out_of_range` set to `"nan"` keep the row and set the bad value
to NaN for the imputer.

| Key | Meaning |
| --- | --- |
| `id` | Object with `column`, `unique`, `drop_missing`, and optional `keep`. Drops missing or duplicate ids. |
| `allowed_values` | List of `{"column", "values"}` rules. Keeps only rows whose value, after trim and lower case, is in the list. |
| `target_numeric` | Object with optional `min`, `exclusive_min`, `max`, `exclusive_max`. Keeps rows where the target is numeric, finite, and in range. |
| `numeric_columns` | Object of `column: rule` for numeric validation. A rule has `nan` (keep NaN by default), optional `min`, `max`, `exclusive_min`, `exclusive_max`, `integer`, `round_down`, and actions `invalid` and `out_of_range` (`drop` or `nan`). Drops or sets bad values to NaN. |
| `drop_if_all_zero` | List of columns. Drops rows where all listed columns are zero. |
| `value_maps` | Object of `column: rule` with `map`, `strip`, `lower`, and `invalid` (`nan` or `drop`). Maps text values to numbers, for example `energy_class`. |
| `string_columns` | Object of `column: rule` with `strip`, optional `integer_string` (convert whole numbers to text), and `missing` (`drop`, `keep`, or `fill` with `fill_value`). Used for `type_of_moradia`: missing values become the `unknown` category. |
| `binary_columns` | Object with `prefixes` or `columns` and `invalid` (`drop` or `nan`). Converts flag columns to 0/1 float values and keeps missing values as NaN. |
| `max_values` | Object of `column: max`. Drops rows where the column is above the max. Keeps NaN. |
| `price_per_area` | Object with `area_column`, `min`, `max`. Drops rows where `target / area_column` is outside the range. Keeps rows with a missing area. |
| `drop_exact_duplicates` | If `true`, drops rows that are exact copies in every column. |
| `to_nan` | List of rules that set bad values to NaN instead of dropping the row. A rule has `column` and one or more of `min` (values below become NaN), `max` (values above become NaN), `less_than_column` (values below another column become NaN). |
| `median_price_for_feature_duplicates` | If `true`, groups rows with the same feature values and keeps one row with the median target. This stops the same property from appearing in both train and test. |

The price-per-area outlier filter uses the fixed bounds in `price_per_area`,
not a quantile learned from the full data.

Binary flags keep their missing values as NaN after cleaning. The pipeline
fills them later with the fixed `binary_imputer` from `imputer_config.json`
and adds no `_imputed` marker for flags. `type_of_moradia` has no NaN after
cleaning; rows with no match use the `unknown` category.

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
| `split_file` | Path to the saved train/validation/test split, from the project root. The split is created on the first run and reused when the config and data are unchanged. Changing `cleaning`, `merge`, `drop_columns`, `price_limit`, `sample_rows`, or the data files regenerates it. |

### Selection and output

| Parameter | Meaning |
| --- | --- |
| `selection_metric` | Metric used to compare candidates and pick the best. Options: `mae`, `rmse`, `rmsle`, `r2`, `mape_pct`. Lower is better except for `r2`, where higher is better. Default: `rmsle`. `rmsle` is the RMSE between the log of the true prices and the log of the predictions; predictions below 0 are set to 0 before the log. An unknown value stops the run with an error. |
| `top_n_params` | How many best parameter sets per model, from the validation sweep, go to the joint search. |
| `saved_models_dir` | Output folder for the trained model files (`.joblib`), from the project root. Each dataset uses its own folder. Final model files store `dataset` and `split_signature` with the model. |
| `results_dir` | Output folder for the result files (`.csv` and `.json`), from the project root. Each dataset uses its own folder. |

### Fusion

`fusion` is optional. It sets the weighted average of the tuned models.

| Parameter | Meaning |
| --- | --- |
| `groups` | Object of group name to model name list. Each group is the simple average of its member models. The default `linear` group averages `linear_regression`, `ridge`, and `lasso`; `rf` and `xgb` are single-model groups. |
| `weight_step` | Grid step for the weights. The weights of all groups sum to 1. For example `0.05` tries every combination in steps of 0.05. |

Fusion runs after the final models are saved. It needs a `<name>_best.joblib` for every listed model. In a normal run, fusion is skipped if one is missing. With `--fusion-only`, a missing file stops the run.

With `--fusion-only`, the pipeline checks every saved model before the weight search. It checks that the file loads, has the expected model name, and has a usable `predict` method. It also predicts on `X_test` and checks for one finite value per row. If the file stores `dataset` or `split_signature`, the check stops on a mismatch. Older files without this metadata get a warning, so the user must confirm that the model uses the same dataset and split.

Fusion uses K-fold cross-validation on the train set with `selection_metric` to pick the weights, then scores the fused model once on the test set. The fused model is saved as `saved_models/<dataset>/fusion_best.joblib`. Result files: `results/<dataset>/fusion_sweep_results.csv` (one row per weight combination) and `results/<dataset>/fusion_results.csv` (best weights and test scores).

## `imputer_config.json`

Single-column imputer names: `median`, `mean`, `constant`, `keep_nan`.

- `median`: fill NaN with the column median.
- `mean`: fill NaN with the column mean.
- `constant`: fill NaN with a fixed value from the config, for example `{"name": "constant", "value": 0}`.
- `keep_nan`: keep NaN values as they are.

The block-level `knn` imputer fills several numeric columns together. It finds the `n_neighbors` closest training rows using scaled numeric features and fills missing values with their average. A column config uses `{"name": "knn", "n_neighbors": 7}`.

`floor_number` uses constant `0` and `number_of_floors` uses constant `1`.
The cleaning step keeps their missing values as NaN; the imputer fills them
inside each fold.

A numeric imputer that fills NaN adds a 0/1 marker column `<col>_imputed` only when the training data has at least one NaN in that column. This applies to normal and `knn` imputers. `keep_nan` adds no marker. A column with no NaN in train gets no marker column.

The Madrid treated file has no NaN and is already one-hot encoded. Its config puts all 354 features in `num_cols`, leaves `cat_cols` empty, and lists `median` for every feature. Its `imputer_sweep` and `knn_sweep` are empty, so the joint sweep has one imputer combo. No `_imputed` columns are created for Madrid.

| Parameter | Meaning |
| --- | --- |
| `imputers` | Default imputer for each numeric column. Each `num_cols` column needs an entry. The model sweeps use these defaults. Columns outside `imputer_sweep` keep them in the joint sweep too. |
| `binary_imputer` | Fixed imputer for all binary flag columns (`has_*`, `is_*`, `orientacao_*`). Missing flags use the `constant` value `0`, with no `<col>_imputed` marker. These flags are not in `imputer_sweep`: a missing flag means the listing text did not mention that feature, so a fixed, visible default is easier to explain than a large extra grid. Many flags are almost always missing, so one marker per flag would add 35 mostly redundant columns. |
| `imputer_sweep` | Columns tested by the joint sweep, and the candidate imputers for each column. The joint sweep tries the full grid: every candidate for every swept column, combined with each other. Binary flags and categorical `type_of_moradia` are not swept. |
| `knn` | Shared KNN settings: `weights` (`uniform` or `distance`) and `feature_columns`, the numeric columns used for neighbour distance. Do not put the derived `lat_lon_sum` in the distance features because it duplicates latitude and longitude. |
| `knn_sweep` | KNN presets tested in the joint sweep. `columns` lists the columns filled by KNN. Each entry in `candidates` gives a `n_neighbors` value. KNN presets are added after the simple grid and override the KNN columns while other columns keep the default imputers. |

`type_of_moradia` has no imputer entry. Cleaning maps missing matches to the
`unknown` category, and one-hot encoding gives that category its own column.
The category shows that the type is unknown without guessing a house type.

## Model config files (`configs/models/*_config.json`)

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
