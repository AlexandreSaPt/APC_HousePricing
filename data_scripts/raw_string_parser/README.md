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
