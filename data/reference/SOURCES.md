# Reference data

## departements-avec-outre-mer.geojson (source, untouched)
- Producer: gregoiredavid/france-geojson (https://github.com/gregoiredavid/france-geojson)
- Content: 101 departments (96 mainland incl. Corsica 2A and 2B, 5 overseas: 971, 972, 973, 974, 976). Properties: code, nom.
- Underlying data: IGN Admin Express COG, 2018 edition. Names and codes: INSEE, 2018 vintage (as stated by the repository page).
- Licence: Etalab open licence, as stated by the repository page. Check the LICENSE of the repository before reuse.
- Downloaded: 2026-12-16 from raw.githubusercontent.com (master branch).
- Limits: 2018 boundaries (later municipal mergers are not reflected), department level only, other overseas
  collectivities (French Polynesia, New Caledonia, Saint-Martin, ...) are NOT included.

## departements-light.geojson (generated)
- Built by `python -m src.data.build_reference` (shapely simplification, tolerance 0.002 degrees, about 200 m).
- For map display ONLY. Never use it for areas, distances or intersections: use the source file.
