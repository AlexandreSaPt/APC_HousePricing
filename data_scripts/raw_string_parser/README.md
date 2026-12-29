# Raw feature parser

`column_finder.ipynb` is a Jupyter notebook that turns details stored in the
`specific_features_raw` column into structured dataset columns. It combines
those extracted features with the original listings, while retaining the
original rows.

Install Jupyter and the notebook's Python packages (`pandas`, `numpy`, and
`matplotlib`) if they are not already available. Run it from this folder so
its relative data paths work:

```bash
cd data_scripts/raw_string_parser
jupyter notebook column_finder.ipynb
```

Run the notebook cells in order. It reads `../../data/raw_idealista.csv` and
writes the processed dataset to `../../data/idealista_w_all_features.csv`.

Run the parser from the command line with `python column_finder.py` when the
current directory is `data_scripts/raw_string_parser`. The notebook is an old
copy and is not part of the workflow.

The parser output feeds `ml_pipeline` directly. Cleaning and imputation happen
there, not in `notebooks/`.

For `floor_number`, positive floors keep their number, basements keep the
negative number (for example `Andar -1` becomes `-1`), `Rés do chão` becomes
`0`, and listings without floor text stay `NaN`. The pipeline fills missing
`floor_number` with constant `0` in the imputation step.
