"""Run the spread model from a point and outline the simulated zones (reuses B's model unchanged)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.contracts import NON_FUEL


def simulate_from_point(lat, lon, half_km, cell_m, wind, wind_dir, humidity, temp, all_fuel=True):
    """Return (grid, SimulationResult). Raises ValueError outside the configured territories."""
    from src.models.spread import simulate
    from src.models.spread.synthetic import SyntheticConfig, generate_inputs
    from src.utils.geo import find_territory, to_projected

    territory = find_territory(lon, lat)
    if territory is None:
        raise ValueError("This point is outside the configured territories. Choose a point inside France.")
    inputs = generate_inputs(SyntheticConfig(territory_id=territory, lon=lon, lat=lat, half_size_km=half_km,
                                             cell_size_m=float(cell_m), wind_speed_ms=float(wind),
                                             wind_dir_from_deg=float(wind_dir), temperature_c=float(temp),
                                             relative_humidity_pct=float(humidity)))
    if all_fuel:
        inputs.fuel[:] = 1
    grid = inputs.grid
    x, y = to_projected(lon, lat, territory)
    row, col = grid.xy_to_rowcol(x, y)
    if not grid.contains(row, col) or inputs.fuel[row, col] == NON_FUEL:
        rows, cols = np.where(inputs.fuel != NON_FUEL)
        i = int(np.argmin((rows - row) ** 2 + (cols - col) ** 2))
        row, col = int(rows[i]), int(cols[i])
    return grid, simulate(inputs, (row, col), seed=42)


def mask_to_geojson(grid, mask) -> Optional[Dict]:
    """Outline of the affected cells as a GeoJSON MultiPolygon in WGS84 (None if empty)."""
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    from src.utils.geo import to_wgs84

    rows, cols = np.where(mask)
    if len(rows) == 0:
        return None
    cs = grid.cell_size_m
    geom = unary_union([box(grid.x_min + c * cs, grid.y_max - (r + 1) * cs, grid.x_min + (c + 1) * cs,
                            grid.y_max - r * cs) for r, c in zip(rows, cols)])
    gj = mapping(geom)
    polys = [gj["coordinates"]] if gj["type"] == "Polygon" else gj["coordinates"]
    return {"type": "MultiPolygon",
            "coordinates": [[[list(to_wgs84(x, y, grid.territory_id)) for x, y in ring] for ring in poly]
                            for poly in polys]}
