# Geocoding and maps

This folder contains two scripts: one adds coordinates to listing data, and
the other turns geocoded data into an interactive map.

## 1. Add coordinates

`lat_long_finder.py` reads an input CSV with a `Location` column, looks up
addresses with OpenStreetMap's Nominatim service, and writes a CSV with
latitude and longitude.

Install its dependencies with `pip install pandas requests`. From this folder:

```bash
cd data_scripts/street_name_parser
python lat_long_finder.py ../../data/raw_idealista.csv --output ../../data/idealista_geocoded.csv --cache geocode_cache.json
```

The input is `data/raw_idealista.csv`. The geocoded output is
`data/idealista_geocoded.csv`; addresses it cannot find are listed in
`data/raw_idealista_not_found.csv`. The cache is saved here as
`geocode_cache.json`, so repeated runs avoid looking up the same addresses
again. The script saves progress while it runs and can be safely rerun.

Nominatim requires at least one request per second. The default delay is 1.1
seconds; please keep it at or above one second.

## 2. Create a map

`plot_map.py` reads a geocoded CSV and creates an interactive HTML map.
Install its dependencies with `pip install pandas folium`. From this folder:

```bash
python plot_map.py ../../data/idealista_geocoded.csv --output porto_district_map.html
```

The input must contain `latitude` and `longitude` columns and a price column
(the script tries to detect the price column automatically). Open
`porto_district_map.html` in a browser to explore the map. Rows without usable
coordinates or prices are skipped.
