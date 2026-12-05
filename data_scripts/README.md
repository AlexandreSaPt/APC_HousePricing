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
   `python idealista_scraper.py --max-listings 10 --output ../../data/raw_idealista.csv`.
   The scraper reads listings from Idealista and saves them in `data/`.
2. **Add coordinates.** From `data_scripts/street_name_parser`, run
   `python lat_long_finder.py ../../data/raw_idealista.csv --output ../../data/idealista_geocoded.csv --cache geocode_cache.json`.
   This reads the scraper's CSV and saves the geocoded CSV and an unmatched-address
   CSV in `data/`.
3. **Make a map.** Still in `data_scripts/street_name_parser`, run
   `python plot_map.py ../../data/idealista_geocoded.csv --output porto_district_map.html`.
   This reads the geocoded CSV and writes an HTML map in this folder.
4. **Extract features.** Open `raw_string_parser/column_finder.ipynb` and run
   its cells from `data_scripts/raw_string_parser`. It reads
   `data/raw_idealista.csv` and writes `data/idealista_features.csv`.

The examples use a small scrape for testing. See each tool's guide for setup,
options, and more detail about its inputs and outputs.
