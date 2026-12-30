# Raw feature parser

`column_finder.py` turns details stored in the `specific_features_raw` column
into structured dataset columns. It combines those extracted features with the
original listings, while retaining the original rows.

Run it from `data_scripts/raw_string_parser` with:

```bash
python column_finder.py
```

It reads `../../data/raw_idealista.csv` and writes
`../../data/idealista_w_all_features.csv`.

The parser output feeds `ml_pipeline` directly. Cleaning and imputation happen
there, not in `notebooks/`. The old `column_finder.ipynb` copy is not part of
the workflow.

Binary flags (`has_*`, `is_*`, `orientacao_*`) are `1` when the feature is
found and `NaN` when it is not found. `type_of_moradia` is `1` to `4` when a
type matches and `NaN` when no type matches. The missing flags stay NaN until
the pipeline imputation step; `type_of_moradia` missing matches become the
`unknown` category in cleaning.

For `floor_number`, positive floors keep their number, basements keep the
negative number (for example `Andar -1` becomes `-1`), `Rés do chão` becomes
`0`, and listings without floor text stay `NaN`. The pipeline fills missing
`floor_number` with constant `0` in the imputation step.
