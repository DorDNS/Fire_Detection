# Data catalogue

Maintained by A. One entry per dataset: producer, URL, licence, download date, period, coverage, resolution, CRS, variables, transformations, limits.

| Dataset | Producer | Licence | Downloaded | Coverage | Use | Limits |
|---|---|---|---|---|---|---|
| D-Fire images and labels | Gaia (gaiasd/DFireDataset) | To verify in the repository LICENSE | 2026-12-16 | Images from the web, surveillance cameras and third-party datasets, no geolocation | Training and evaluation of Model 1 (classes 0 smoke, 1 fire) | Official train/test contain near-duplicate frames (about 74% of sampled AoF test images have a near-duplicate in train), so a regrouped split is used. 1,336 images come from third-party sources (prefix PublicDataset). |
| France departments GeoJSON | gregoiredavid/france-geojson, from IGN Admin Express COG 2018 | Etalab open licence (to confirm) | 2026-12-16 | 101 departments, mainland and 5 overseas | Base map of the national overview | 2018 boundaries, department level only, overseas collectivities not included. See data/reference/SOURCES.md |
