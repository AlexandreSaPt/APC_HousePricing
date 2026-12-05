# APC House Pricing

This project explores house prices in Portugal's Porto district. The main
folders are:

| Folder | What it contains |
|---|---|
| [`data/`](data/) | Listing data and datasets prepared for analysis. |
| [`data_scripts/`](data_scripts/) | Tools for collecting, preparing, and mapping listing data. Start with its [guide](data_scripts/README.md). |
| [`notebooks/`](notebooks/) | Jupyter notebooks for exploring data, preparing models, and evaluating results. |

## Data flow

The scripts in `data_scripts/` can collect listings, add location coordinates,
and extract structured features. Their outputs are saved in `data/`. The
notebooks in `notebooks/` use the data for exploration and modelling.

For setup and step-by-step commands, see the [data tools guide](data_scripts/README.md).

## Data note

Listing data comes from Idealista. Follow the site's terms and use the data
for research or education.
