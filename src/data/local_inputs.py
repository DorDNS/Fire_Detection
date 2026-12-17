"""OWNER: B. Public interface of the data layer. Keep this signature stable."""
from __future__ import annotations

from typing import Optional

import numpy as np
from rasterio.transform import Affine

from src.contracts import LocalInputs, NON_FUEL
from src.utils.geo import LocalGrid, to_wgs84
from src.features.weather import build_weather_fields
from src.features.vegetation import load_fuel_proxy, map_worldcover_to_fuel
from src.features.terrain import (
    load_terrain,
)


def _grid_transform(grid: LocalGrid) -> Affine:
    """Rasterio affine transform for a LocalGrid (north-up, square cells)."""
    return Affine(
        grid.cell_size_m, 0.0, grid.x_min,
        0.0, -grid.cell_size_m, grid.y_max,
    )


def _grid_center_wgs84(grid: LocalGrid) -> tuple[float, float]:
    """Return (lon, lat) of the grid centre in WGS84."""
    cx, cy = grid.cell_center(grid.n_rows // 2, grid.n_cols // 2)
    return to_wgs84(cx, cy, grid.territory_id)


def load_local_inputs(grid: LocalGrid, start_time_utc: str) -> LocalInputs:
    """Build the inputs of Model 2 for a local grid and a start time.

    Fuel proxy, terrain and weather come from configs/data_sources.yaml.
    Every source id is written in LocalInputs.sources. Missing data raises a
    clear error or is flagged in sources, never silently invented. Coarse
    data (weather ~9 km) is not presented as fine.

    Steps:
      1. Weather from Open-Meteo at the grid centre (scalar, broadcast).
      2. Fuel proxy from ESA WorldCover (reprojected to the grid).
      3. Terrain (slope/aspect) from open DEM; degraded to flat if source
         is not yet configured (flagged in sources).
    """
    n_rows, n_cols = grid.shape
    transform = _grid_transform(grid)
    lon, lat = _grid_center_wgs84(grid)

    # ---- 1. Weather (scalar, ~9 km, broadcast to all cells) ----
    (
        temperature_c,
        relative_humidity_pct,
        wind_speed_ms,
        wind_dir_deg,
        precip_mm_24h,
        weather_sources,
    ) = build_weather_fields(lat, lon, start_time_utc, (n_rows, n_cols))

    # ---- 2. Fuel proxy (ESA WorldCover, 10 m, reprojected to grid) ----
    try:
        fuel_map = load_fuel_proxy(
            rows=slice(0, n_rows),
            cols=slice(0, n_cols),
            transform=transform,
            crs=grid.crs,
            cell_size_m=grid.cell_size_m,
        )
        fuel = fuel_map.fuel.astype(int)
    except Exception as exc:
        # Fuel is essential: raise a clear error, never invent.
        raise RuntimeError(
            f"Fuel proxy unavailable for territory '{grid.territory_id}': {exc}"
        ) from exc

    # ---- 3. Terrain (slope/aspect from DEM; flat fallback if CDS unavailable) ----
    terrain = load_terrain(
        rows=slice(0, n_rows),
        cols=slice(0, n_cols),
        transform=transform,
        crs=grid.crs,
        cell_size_m=grid.cell_size_m,
    )
    slope_deg = terrain.slope_deg.astype(float)
    aspect_deg = terrain.aspect_deg.astype(float)
    terrain_source = terrain.source_id
    terrain_note = terrain.note

    # ---- Assemble sources ----
    sources: dict[str, str] = {}
    sources.update(weather_sources)
    sources["fuel"] = fuel_map.source_id
    sources["fuel_resolution_m"] = str(fuel_map.native_resolution_m)
    sources["fuel_note"] = fuel_map.note
    sources["terrain"] = terrain_source
    if terrain_note:
        sources["terrain_note"] = terrain_note

    inputs = LocalInputs(
        grid=grid,
        fuel=fuel,
        slope_deg=slope_deg,
        aspect_deg=aspect_deg,
        wind_speed_ms=wind_speed_ms,
        wind_dir_deg=wind_dir_deg,
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        precip_mm_24h=precip_mm_24h,
        sources=sources,
    )
    inputs.validate()
    return inputs
