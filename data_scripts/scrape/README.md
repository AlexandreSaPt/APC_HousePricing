# Idealista scraper

This script collects property listings from Idealista and saves them as a CSV.
It does not read a local input file; it starts from the selected Idealista
search pages.

## Setup

From the repository root, install the packages and browser it needs:

```bash
pip install playwright beautifulsoup4 lxml python-dotenv
playwright install chromium
```

## Run

Run commands from this folder:

```bash
cd data_scripts/scrape

# Test with a small number of listings
python idealista_scraper.py --max-listings 10 --output ../../data/test_listings.csv

# Scrape all configured municipalities
python idealista_scraper.py --municipalities all --output ../../data/raw_idealista.csv
```

The default output is `../../data/raw_idealista.csv` (relative to this folder).
Use `--operation arrendar` for rentals instead of the default `comprar`, or
`--url URL` to provide a specific search page. The CSV is updated as listings
are collected; use a new output filename if you want a separate dataset.

Idealista may block automated requests, and its terms apply. Keep runs modest
and for research or education.
