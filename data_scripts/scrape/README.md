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

# Scrape all configured municipalities
python idealista_scraper.py
```

The default output is `../../data/raw_idealista.csv` (relative to this folder). The CSV is updated as listings
are collected; use a new output filename if you want a separate dataset.

Idealista may block automated requests. That is way a webhook to a Discord server was created.
