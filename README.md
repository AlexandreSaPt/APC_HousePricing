# APC House Pricing

This project explores house prices in Portugal's Porto district and rental
prices in Madrid. The main folders are:

| Folder                           | What it contains                                                                                                                                  |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`data/`](data/)                 | Listing data and datasets prepared for analysis.                                                                                                  |
| [`data_scripts/`](data_scripts/) | Tools for collecting, preparing, and mapping listing data. Start with its [guide](data_scripts/README.md).                                        |
| [`ml_pipeline/`](ml_pipeline/)   | Config-driven cleaning, imputation, model training, sweeps, and fusion for the Porto and Madrid datasets. See its [guide](ml_pipeline/README.md). |

## Data flow

The scripts in `data_scripts/` can collect listings, add location coordinates,
and extract structured features. Their outputs are saved in `data/`.
`ml_pipeline/` reads the selected dataset input, applies its cleaning rules,
and saves the cleaned data. For Porto, it reads
`data/idealista_w_all_features.csv`, merges the existing coordinates from
`data/idealista_geocoded.csv`, uses the rules from
`ml_pipeline/configs/datasets/porto/pipeline_config.json`, and saves the
cleaned data to `data/dataset_trabalhado.csv`. For Madrid, it reads
`data/idealista_madrid_tratado.csv`, uses the rules from
`ml_pipeline/configs/datasets/madrid/pipeline_config.json`, and saves the
cleaned data to `data/dataset_trabalhado_madrid.csv`. It then runs imputation
and models. Do not rerun geocoding unless the coordinates changed.

Run one dataset at a time from the project root: `python -m ml_pipeline.run_pipeline --dataset porto` (default) or `--dataset madrid`. Each dataset has its own config, split, results, and saved models.

For setup and step-by-step commands, see the [data tools guide](data_scripts/README.md)
and the [pipeline guide](ml_pipeline/README.md).

## Data note

Listing data comes from Idealista.
