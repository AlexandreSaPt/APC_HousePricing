# ml_pipeline

Training and sweep pipeline for the house price models.

Run all models and sweeps from the project root:

```text
python -m ml_pipeline.run_pipeline
```

To run only one model, or a list of models, add `--model` with the model
name (the config file name without `_config.json`):

```text
python -m ml_pipeline.run_pipeline --model xgb
python -m ml_pipeline.run_pipeline --model xgb rf
```

All other steps run the same way: model sweeps, top params, joint sweep,
final report, and then fusion. Fusion needs a saved model for every model in
its groups. If a run with `--model` leaves some of them missing, fusion is
skipped with a message. `final_results.csv` holds only the selected models.
With no `--model`, all models run.

Selection uses `selection_metric` from `pipeline_config.json` (default
`rmsle`). The supported metrics are `mae`, `rmse`, `rmsle`, `r2`, and
`mape_pct`. Lower is better except for `r2`. An unknown value stops the run
with an error. All supported metrics are still written in the result files.

For a quick test of the pipeline, set `sample_rows` in
`pipeline_config.json` to a small number (for example 1000). The loader then
uses a random subset of that size. Set it to `null` to use the full dataset.

The train/validation/test split is saved on the first run and reused on later
runs when the config and data are unchanged. This keeps the test set fixed.

`configs/README.md` explains each parameter in the config files.

## Pipeline at a glance

```text
Parser CSV (data/idealista_w_all_features.csv)
  + coordinate merge (data/idealista_geocoded.csv) from pipeline_config.json
  │  cleaning: id/allowed_values/target checks, numeric validation,
  │  value maps, binary flags, max_values/price_per_area, to_nan, duplicates
  │  price_limit, drop rows with no target
  │  → save cleaned data (data/dataset_trabalhado.csv) before sampling
  │  sample_rows
  ▼
Split rows: train / validation / test
  │  each fit adds derived_columns inside its own pipeline
    │  ├─ train + validation ──► Step 1: model sweeps (every *_config.json except pipeline_config.json and imputer_config.json)
  │                           → results/<name>_sweep_results.csv
  │                           → results/<name>_top_params.json
  │
  ├─ train only, K-fold ──► Step 2: joint sweep
  │                           top params × every imputer combo (full grid)
  │                           → results/joint_sweep_results.csv
  │
  ├─ train to fit, test ──► Step 3: final report (best config per model)
  │                           → saved_models/<name>_best.joblib
  │                           → results/final_results.csv
  │
  └─ saved models, train K-fold ──► Step 4: fusion (weighted average groups)
                              → saved_models/fusion_best.joblib
                              → results/fusion_sweep_results.csv
                              → results/fusion_results.csv
```

The test set is used only in Step 3 and Step 4, once each, for the final
scores. No choice uses it: model sweeps use the validation set, and the joint
sweep and fusion weights use K-fold CV on the train set.

## Imputation strategies

Some columns have missing values (NaN). An imputation strategy fills those
values with a rule. Each strategy is a small named piece of code that takes a
column and returns a new column.

There are two kinds of strategies.

### 1. Generic strategies (work on any column)

These look only at the column itself, so the same rule works for any column
the user gives it:

- `median`: fill NaN with the median of the column. (implemented)
- `mean`: fill NaN with the average of the column. (implemented)
- `mode`: fill NaN with the most common value. (planned)
- `constant`: fill NaN with a fixed value from the config. (implemented)
- `keep_nan`: do not fill; leave NaN in place. XGBoost accepts NaN. Modern
  scikit-learn (1.4+) also lets RandomForest accept NaN; older versions fail.
  (implemented)

### 1b. Block-level strategies

These use several columns together:

- `knn`: fill missing numeric values from the `n_neighbors` closest training
  rows, using scaled numeric features for distance. Configure it with
  `knn` settings and `knn_sweep` in `imputer_config.json`. (implemented)

### 2. Column-specific strategies (tailored for one column)

Some columns need a rule that only makes sense for that column:

- `area_util_m2`: could fill from `area_bruta_m2` with a `fill_from`
  strategy. (not done for now; missing values stay as NaN and the column is
  imputed like the other numeric columns)
- `floor_number`: a missing value may mean "Rés do chão", so it can be 0.
  Implemented as the generic `constant` imputer with value `0`.
- `number_of_floors`: missing values use the generic `constant` imputer with
  value `1`.
- Any other column with a known meaning.

## Folder and interface

```text
ml_pipeline/
├── cleaning/
│   ├── __init__.py              # exports apply_cleaning, load_raw_dataframe
│   └── clean.py                 # config-driven cleaning and coordinate merge
├── imputers/
│   ├── __init__.py              # registry: name -> strategy class
│   ├── base_imputer.py          # BaseImputer: fit(df, column), transform(df)
│   ├── median_imputer.py        # "median"
│   ├── mean_imputer.py          # "mean"
│   ├── constant_imputer.py      # "constant"
│   └── keep_nan_imputer.py      # "keep_nan"
├── preprocessing/
│   ├── column_imputer.py        # sklearn transformer: one column + one imputer
│   ├── column_imputed_indicator.py # 0/1 column: 1 where a value was imputed
│   ├── derived_columns.py       # sklearn transformer: adds columns from formulas
│   ├── knn_block_imputer.py     # sklearn transformer: block-level KNN imputer
│   └── preprocessor.py          # builds the preprocessor from config
├── models/
│   ├── lasso_model.py
│   ├── linear_base.py
│   ├── linear_regression_model.py
│   ├── NN_baseline.py
│   ├── fusion_model.py          # weighted average of the model groups
│   ├── rf_model.py
│   ├── ridge_model.py
│   └── xgb_model.py
├── configs/
│   ├── imputer_config.json      # default imputer per column, sweep, and KNN presets
│   ├── lasso_config.json
│   ├── linear_regression_config.json
│   ├── nearest_neighbours_config.json
│   ├── pipeline_config.json     # data, split, selection metric, fusion, and output settings
│   ├── rf_config.json
│   ├── ridge_config.json
│   ├── xgb_config.json
│   └── README.md                # explains each config parameter
├── saved_models/                # generated model files (.joblib)
├── results/                     # generated result files (.csv and .json)
│   └── README.md                # explains each result file
├── analysis/
│   ├── missing_values.ipynb     # NaN cells: tables and pie charts (overall and per column)
│   └── visualize.ipynb
├── base_trainer.py
├── data.py
├── fusion.py                    # weight sweep and fused model
├── metrics.py                   # shared metric keys, direction, and checks
├── run_pipeline.py
└── README.md
```

Each strategy has a name. The name lets the pipeline sweep several strategies
per column and compare the scores of the trained model.

Each strategy uses two steps:

- `fit(df, column)`: learn from the training data only.
- `transform(df)`: return the column with NaN filled.

The fit step runs on the training data only. This stops test data from
changing the learned values (for example the median).

The strategy is stored inside the saved model, so a script can load the
model and predict on raw rows without repeating the imputation.

## Imputed-value indicator

For each numeric column whose imputer fills missing values (`median`, `mean`,
`constant`), the preprocessor adds a binary column `<column>_imputed`: 1 if the
imputer filled that cell, 0 if the original value was present.

The marker is added only when the training data has at least one NaN in that
column. A column with no NaN in the training data gets no marker column. The
same rule applies to KNN columns. Derived columns are checked after their
formula is applied. If validation or test data has a NaN in a column that had
no NaN in train, the imputer still fills it, but there is no marker column.

Binary flags are missing when the listing text does not mention the feature.
They use the fixed `binary_imputer` from `imputer_config.json` (constant `0`)
and are not swept. They get no `_imputed` marker. Many flags are almost always
the same value (missing or `0` after filling), so a marker per flag adds many
columns with little extra information. `type_of_moradia` missing matches
become the `unknown` category during cleaning; one-hot encoding gives
`unknown` its own column.

- Numeric columns with `keep_nan` get **no** marker column, because nothing is imputed.
- Marker columns are fixed by the training data, not swept.
- The marker is created inside the sklearn pipeline. It is fitted per
  cross-validation fold and stored inside the saved model. The train/validation/test
  split uses the full train set for the decision, so all folds and the final
  model have the same columns.
- The imputer reports the marker with `imputed_mask(df)` in
  `base_imputer.py`. New imputers that fill NaN get it automatically.
- The marker column is not scaled (it stays 0/1).

The preprocessor output looks like this:

```text
ColumnTransformer (inside the saved model)
│
├─ numeric column, imputer median, mean or constant
│    impute → scale        → <column>
│    impute → 0/1 marker   → <column>_imputed
│
├─ numeric column, imputer keep_nan
│    fill nothing → scale  → <column>  (NaN stays, no marker)
│
├─ binary column, fixed binary_imputer (constant 0)
│    impute                → <column>  (no marker)
│
└─ categorical column (type_of_moradia, with unknown category)
     OneHotEncoder         → one 0/1 column per category
```

## Derived columns

`derived_columns` in `pipeline_config.json` lists columns that the pipeline
builds from other columns. Each rule has a `column` name and a `formula`:

```json
"derived_columns": [
  {"column": "lat_lon_sum", "formula": "latitude + longitude"}
]
```

- A formula uses column names, numbers and the operators `+ - * /` only.
  Parentheses are allowed.
- The input columns must exist in the CSV.
- A formula must use feature columns only. The target column is not in `X`,
  so a formula that uses it fails with an error.
- Each derived column must be listed in `num_cols` or `cat_cols`. A
  numeric derived column also needs an entry in `imputer_config.json`.
- `DerivedColumns` runs first in the preprocessor, before the column
  handling. It learns nothing from the data. It runs inside each
  cross-validation fold and is saved inside the `.joblib` model.
- If the CSV has a column with the same name, add it to `drop_columns`.
  The pipeline then drops the CSV copy and builds the column fresh.

The preprocessor output with derived columns looks like this:

```text
Pipeline (inside the saved model)
│
├─ derive: DerivedColumns     add <column> from formula
├─ knn: KnnBlockImputer       fill KNN columns and add their markers
│
└─ columns: ColumnTransformer (impute, scale, markers, one-hot)
```

## Imputer sweep

`pipeline_config.json` holds the data and split settings (`data_path`,
`target`, `price_limit`, `drop_columns`, `sample_rows`, `test_size`,
`validation_size`, `random_state`), the feature columns (`num_cols`,
`cat_cols`), the derived column rules (`derived_columns`), the metric,
`top_n_params`, and `cv_folds`.

`imputer_config.json` holds the imputer settings:

- `imputers`: the default strategy for each numeric column.
- `imputer_sweep`: per column, the list of strategies to test.

The model sweeps (Step 1) use the default `imputers`. The joint sweep
(Step 2) tests every combination of the candidates in `imputer_sweep`:
the full grid over the swept columns. Columns outside `imputer_sweep` keep
their default from `imputers`. It then adds the KNN presets from `knn_sweep`
(`k = 7` and `k = 9`), which override the selected columns in `knn_sweep.columns`.
The current config has 256 simple combinations plus 2 KNN presets, for 258
combinations in total.

The joint sweep prints a warning if a column in `imputer_sweep` has no NaN in
the training set. All candidates give the same result for such a column, so
it is better to remove it from `imputer_sweep`.

## Second step: combine imputers and model parameters

The model sweeps use the configured default imputers (`median` for most
columns, `constant` for `floor_number` and `number_of_floors`). The joint
sweep then picks the imputer combination and the parameters for each model
together.

The runner does these steps:

1. **Split the data three ways.** Use train, validation, and test sets
   (`test_size` and `validation_size` in `pipeline_config.json`). No
   selection step uses the test set.
2. **Run the model sweeps on the train set with the default imputers.**
   Score them on the validation set. For each model, keep the top N
   parameter sets (`top_n_params` in the config, default 2).
3. **Build the imputer combinations.** Every column in `imputer_sweep`
   takes every candidate in its list. This is the full grid. For example,
   with two columns and two candidates each:

   ```text
   combo             area_util_m2   lote_size_m2
   1                 median         median
   2                 median         mean
   3                 mean           median
   4                 mean           mean
   ```

   The number of combos is the product of the candidate counts. The current
   config sweeps 8 numeric columns with 2 candidates each, so it has
   `2^8 = 256` combos. Binary flags are not swept. With 3 columns and 5
   candidates each, it is 125 combos.
4. **Test each top parameter set with each imputer combination** for each
   model (the joint search).
5. **Select with K-fold cross-validation on the train set** (`cv_folds` in
   the config, default 3). Selection uses the mean fold score. Each fold
   fits its imputer on its own training part only, so there is no leakage
   between folds.
6. **Report on the test set once.** For each model, fit its best config on
   the train set and report its score on the test set. The test score is
   used only for the report, not for any choice.
7. **Fuse the tuned models.** Combine the saved models in their groups. The
   `linear` group is the mean of `linear_regression`, `ridge`, and `lasso`;
   `rf` and `xgb` are single-model groups. Sweep the group weights with
   K-fold CV on the train set, select the best weights with
   `selection_metric`, and report the fused model on the test set once.

Output files (one row per run, written at the end of each step):

- In `saved_models/`: `<name>_best.joblib`, the best config of each model,
  fitted on train, and `fusion_best.joblib`, the fused model with its
  groups and weights.
- In `results/`: the CSV and JSON result files, for example
  `final_results.csv` (one row per model, with its best config, CV score,
  and test score), `joint_sweep_results.csv` (one row per model, parameter
  set, and imputer combination), `fusion_sweep_results.csv` (one row per
  weight combination), and `fusion_results.csv` (best weights and test
  scores).

`results/README.md` explains each result file.

The cost grows as `models × top N × imputer combos × K folds`. The number of
imputer combos is the product of the candidate counts in `imputer_sweep`.
With the current sweep (N = 2, K = 3, 8 numeric columns with 2 candidates:
256 combos), the grid is much larger. Add candidates only when you accept the
extra runtime.

## Known limitation (fixed for selection)

The older runner picked the best params by the test score, so the score was
a little too optimistic. The second step above fixes the selection: model
sweeps use the validation set, the joint search uses cross-validation on the
train set, and the test set is used only for the final reports in Step 3 and
Step 4.

## Current state

Generic imputers `median`, `mean`, `constant`, and `keep_nan` are implemented
and used inside the saved pipeline. The block-level `knn` imputer is also
implemented and tested through `knn_sweep`. Missing `area_util_m2` is not filled from
`area_bruta_m2`: it stays as NaN and is handled by the configured imputer
(median by default). `floor_number` uses constant `0` and `number_of_floors`
uses constant `1`. Binary flags use the fixed `binary_imputer` constant `0`
and are not swept; their missing values stay NaN in the cleaned data, and the
pipeline fills them without `_imputed` markers. `type_of_moradia` missing matches are
mapped to the `unknown` category during cleaning. `mode` and other
column-specific imputers are not written yet. Cleaning lives in
`ml_pipeline/cleaning/clean.py` and is configured in `pipeline_config.json`;
the pipeline reads the parser output (`data/idealista_w_all_features.csv`) and
merges the existing coordinates from `data/idealista_geocoded.csv` by id. The
cleaned, merged data is saved to `data/dataset_trabalhado.csv` before sampling
and the split. The notebook folder is not used by the workflow and the notebook
export cells are retired. The second selection step (joint model + imputer
search with cross-validation) is implemented in `run_pipeline.py`. The
imputed-value indicator is implemented too: a numeric column with an imputer
that fills NaN gets a `<column>_imputed` column only when the training data has
at least one NaN in that column. This applies to normal and KNN imputers.
Binary flags use the fixed constant `0` without markers. Model fusion is implemented in
`ml_pipeline/fusion.py` with the weighted average groups from
`pipeline_config.json`. Selection uses the shared metric helpers in
`ml_pipeline/metrics.py`, including `rmsle`. An unknown `selection_metric`
stops the run with an error.
