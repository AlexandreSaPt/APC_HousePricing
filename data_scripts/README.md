# Data tools

This folder contains tools for collecting listings, preparing data, and viewing
it on a map. Run the commands below from the folder shown in each section.

| Tool | What it does | Guide |
|---|---|---|
| `scrape` | Downloads listing data from Idealista into a CSV. | [scrape/README.md](scrape/README.md) |
| `street_name_parser` | Adds coordinates to a CSV and creates an interactive map. | [street_name_parser/README.md](street_name_parser/README.md) |
| `raw_string_parser` | Extracts structured features from raw listing details. | [raw_string_parser/README.md](raw_string_parser/README.md) |

## Typical workflow

1. **Collect listings.** From `data_scripts/scrape`, run
   `python idealista_scraper.py`.
   The scraper reads listings from Idealista and saves them in `data/`.
2. **Extract features.** From `data_scripts/raw_string_parser`, run
   `python column_finder.py`. It reads `../../data/raw_idealista.csv` and writes
   `../../data/idealista_w_all_features.csv`, dropping the advertiser commentary.
3. **Add coordinates.** From `data_scripts/street_name_parser`, run
   `python lat_long_finder.py ../../data/raw_idealista.csv --output ../../data/idealista_geocoded.csv`.
   This reads the scraper's CSV and saves the geocoded CSV and an unmatched-address
   CSV in `data/`. Do not rerun this step when the existing coordinates are still valid.
4. **Make a map.** Still in `data_scripts/street_name_parser`, run
   `python plot_map.py ../../data/idealista_geocoded.csv --output porto_district_map.html`.
   This reads the geocoded CSV and writes an HTML map in this folder.
5. **Clean and model.** From the project root, run
   `python -m ml_pipeline.run_pipeline` (or `--dataset porto`). The Porto
   pipeline reads `data/idealista_w_all_features.csv`, merges the existing
   coordinates from `data/idealista_geocoded.csv`, applies the cleaning rules
   from `ml_pipeline/configs/datasets/porto/pipeline_config.json`, and saves
   the cleaned data to `data/dataset_trabalhado.csv`.

   The Madrid dataset uses the treated file
   `data/idealista_madrid_tratado.csv` (prepared by
   `notebooks/Madrid_Rental_DataTreatment_2.ipynb` from
   `data/idealista_madrid_original.csv`). Run it with
   `python -m ml_pipeline.run_pipeline --dataset madrid`. Its config is in
   `ml_pipeline/configs/datasets/madrid/`, and its outputs stay in the
   Madrid folders.

The notebooks folder is not part of this workflow. The notebook export cells
are retired.
