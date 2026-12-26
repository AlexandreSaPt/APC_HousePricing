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

All other steps run the same way: greedy imputers, top params, joint sweep,
then one test score per selected model. `final_results.csv` holds only the
selected models. With no `--model`, all models run.

For a quick test of the pipeline, set `sample_rows` in
`pipeline_config.json` to a small number (for example 1000). The loader then
uses a random subset of that size. Set it to `null` to use the full dataset.

`configs/README.md` explains each parameter in the config files.

## Pipeline at a glance

```text
CSV file (pipeline_config.json)
  │  drop_columns, price_limit, drop rows with no target, sample_rows
  ▼
Split rows: train / validation / test
  │
  ├─ train + validation ──► Step 1: greedy imputers (imputer_config.json)
  │                           → results/imputer_sweep_results.csv
  │                           → results/chosen_imputers.json
  │
  ├─ train + validation ──► Step 2: model sweeps (rf_config.json, xgb_config.json)
  │                           → results/<name>_sweep_results.csv
  │                           → results/<name>_top_params.json
  │
  ├─ train only, K-fold ──► Step 3: joint sweep (top params × imputer combos)
  │                           → results/joint_sweep_results.csv
  │
  └─ train to fit, test ──► Step 4: final report (best config per model)
                              → saved_models/<name>_best.joblib
                              → results/final_results.csv
```

The test set is used only in Step 4. No choice in Steps 1 to 3 looks at it.

## Imputation strategies

Some columns have missing values (NaN). An imputation strategy fills those
values with a rule. Each strategy is a small named piece of code that takes a
column and returns a new column.

Two kinds of strategies will exist.

### 1. Generic strategies (work on any column)

These look only at the column itself, so the same rule works for any column
the user gives it:

- `median`: fill NaN with the median of the column. (implemented)
- `mean`: fill NaN with the average of the column. (implemented)
- `mode`: fill NaN with the most common value. (planned)
- `constant`: fill NaN with a fixed value from the config. (planned)
- `keep_nan`: do not fill; leave NaN in place. XGBoost accepts NaN. Modern
  scikit-learn (1.4+) also lets RandomForest accept NaN; older versions fail.
  (implemented)

### 2. Column-specific strategies (tailored for one column)

Some columns need a rule that only makes sense for that column:

- `area_util_m2`: could fill from `area_bruta_m2` with a `fill_from`
  strategy. (not done for now; missing values stay as NaN and the column is
  imputed like the other numeric columns)
- `floor_number`: a missing value may mean "Rés do chão", so it can be 0.
  (planned)
- Any other column with a known meaning.

## Folder and interface

```text
ml_pipeline/
├── imputers/
│   ├── __init__.py              # registry: name -> strategy class
│   ├── base_imputer.py          # BaseImputer: fit(df, column), transform(df)
│   ├── median_imputer.py        # "median"
│   ├── mean_imputer.py          # "mean"
│   └── keep_nan_imputer.py      # "keep_nan"
├── preprocessing/
│   ├── column_imputer.py        # sklearn transformer: one column + one imputer
│   ├── column_imputed_indicator.py # 0/1 column: 1 where a value was imputed
│   └── preprocessor.py          # builds the ColumnTransformer from config
├── models/
│   ├── rf_model.py
│   └── xgb_model.py
├── configs/
│   ├── pipeline_config.json     # data, split, and output settings
│   ├── imputer_config.json      # default imputer per column + sweep + selection model
│   ├── rf_config.json
│   ├── xgb_config.json
│   └── README.md                # explains each config parameter
├── saved_models/                # generated model files (.joblib)
├── results/                     # generated result files (.csv and .json)
│   └── README.md                # explains each result file
├── analysis/
│   └── visualize.ipynb
├── base_trainer.py
├── data.py
├── metrics.py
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

The strategy is stored inside the saved model, so a notebook can load the
model and predict on raw rows without repeating the imputation.

## Imputed-value indicator

For each numeric column whose imputer fills missing values (`median`, `mean`),
the preprocessor adds a binary column `<column>_imputed`: 1 if the imputer
filled that cell, 0 if the original value was present.

- Columns with `keep_nan` get **no** marker column, because nothing is imputed.
- The marker is always added (fixed, not swept).
- The marker is created inside the sklearn pipeline. It is fitted per
  cross-validation fold and stored inside the saved model.
- The imputer reports the marker with `imputed_mask(df)` in
  `base_imputer.py`. New imputers that fill NaN get it automatically.
- The marker column is not scaled (it stays 0/1).

The preprocessor output looks like this:

```text
ColumnTransformer (inside the saved model)
│
├─ numeric column, imputer median or mean
│    impute → scale        → <column>
│    impute → 0/1 marker   → <column>_imputed
│
├─ numeric column, imputer keep_nan
│    fill nothing → scale  → <column>  (NaN stays, no marker)
│
├─ binary column
│    passthrough           → <column>
│
└─ categorical column
     OneHotEncoder         → one 0/1 column per category
```

## Imputer selection step

`pipeline_config.json` holds the data and split settings (`data_path`,
`target`, `price_limit`, `drop_columns`, `sample_rows`, `test_size`,
`validation_size`, `random_state`), the feature columns (`num_cols`,
`cat_cols`), the metric, `top_n_params`, and `cv_folds`.

`imputer_config.json` holds the imputer settings:

- `imputers`: the default strategy for each numeric column.
- `imputer_sweep`: per column, the list of strategies to test.
- `imputer_candidates`: the strategies used to build the imputer combos.
- `imputer_selection`: the fixed model and params used to compare them.

The runner first tests each candidate for each column in `imputer_sweep`, with
the other columns at their defaults. It uses the fixed model in
`imputer_selection`. It keeps the strategy with the best score
(`selection_metric`) and writes:

- `results/imputer_sweep_results.csv`: the score of every candidate.
- `results/chosen_imputers.json`: the chosen strategy per column.

Then the model sweeps (for example `rf_config.json`) run with the chosen
strategies.

## Second step: combine imputers and model parameters

The greedy imputer step picks each column with one fixed model and the other
columns at their defaults. So the choice is good for that model, not proven
best for all models. The second step tests the two choices together.

The runner does these steps:

1. **Split the data three ways.** Use train, validation, and test sets
   (`test_size` and `validation_size` in `pipeline_config.json`). No
   selection step uses the test set.
2. **Keep the greedy step as a fast filter.** It runs on the train set and
   scores on the validation set. It gives the chosen imputer per column.
3. **Run the model sweeps on the train set with the greedy imputers.** Score
   them on the validation set. For each model, keep the top N parameter sets
   (`top_n_params` in the config, default 2).
4. **Build the imputer combinations.** The columns in `imputer_sweep` change.
   The combos are:
   - all columns at the greedy choice (the baseline);
   - all columns `median`;
   - all columns `mean`;
   - all columns `keep_nan`;
   - one column changed at a time from the greedy choice.
   The names come from `imputer_candidates`. This is much smaller than the
   full grid of every imputer for every column. For example, with two
   columns in `imputer_sweep` and greedy choice (median, median):

   ```text
   combo             lote_size_m2   construction_year
   greedy            median         median
   all median        median         median
   all mean          mean           mean
   all keep_nan      keep_nan       keep_nan
   one change        mean           median
   one change        keep_nan       median
   one change        median         mean
   one change        median         keep_nan
   ```
5. **Test each top parameter set with each imputer combination** for each
   model (the joint search).
6. **Select with K-fold cross-validation on the train set** (`cv_folds` in
   the config, default 3). Selection uses the mean fold score. Each fold
   fits its imputer on its own training part only, so there is no leakage
   between folds.
7. **Report on the test set once.** For each model, fit its best config on
   the train set and report its score on the test set. The test score is
   used only for the report, not for any choice.

Output files (one row per run, written at the end of each step):

- In `saved_models/`: `<name>_best.joblib`, the best config of each model,
  fitted on train.
- In `results/`: the CSV and JSON result files, for example
  `final_results.csv` (one row per model, with its best config, CV score,
  and test score) and `joint_sweep_results.csv` (one row per model,
  parameter set, and imputer combination).

`results/README.md` explains each result file.

The cost grows as `models × top N × imputer combinations × K folds`. With
the defaults (N = 2, K = 3) this stays practical. Raise them in the config
for a finer search.

## Known limitation (fixed for selection)

The older runner picked the best params by the test score, so the score was
a little too optimistic. The second step above fixes the selection: greedy
imputers and model sweeps use the validation set, the joint search uses
cross-validation on the train set, and the test set is used only for the
final report.

## Current state

Generic imputers `median`, `mean`, and `keep_nan` are implemented and used
inside the saved pipeline. Missing `area_util_m2` is not filled from
`area_bruta_m2`: it stays as NaN and is handled by the configured imputer
(median by default). `mode`, `constant`, and column-specific imputers are
not written yet. The second selection step (joint
model + imputer search with cross-validation) is implemented in
`run_pipeline.py`. The imputed-value indicator is implemented too: every
column with an imputer that fills NaN gets a `<column>_imputed` column.
