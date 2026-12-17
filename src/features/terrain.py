"""Terrain feature builder for Model 2 (OWNER: B).

Derives slope (degrees) and aspect (degrees, direction the slope faces /
downhill direction) from a digital elevation model.

Source: OpenTopoData SRTM30m (free, global, no API key required) or flat
fallback if the API is unavailable. Resolution ~30 m (SRTM). License must
be verified per territory — OpenTopoData aggregates multiple public DEM
sources (SRTM, ASTER, etc.).

No CDS DEM/elevation dataset exists for France (verified by enumerating all
172 CDS datasets), so CDS is not used for terrain.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import requests


TERRAIN_SOURCE_ID_OPENTOPO = "opentopodata_srtm30m"
TERRAIN_SOURCE_ID_NONE = "none"

OPENTOPO_BASE_URL = "https://api.opentopodata.org/v1/srtm30m"
OPENTOPO_BATCH_SIZE = 100  # locations per request to avoid URL length limits


@dataclass(frozen=True)
class TerrainFields:
    slope_deg: np.ndarray      # degrees, 0 = flat
    aspect_deg: np.ndarray     # degrees, 0 = north, clockwise (downhill dir)
    source_id: str
    native_resolution_m: Optional[float]
    note: str


def compute_slope_aspect(
    elevation: np.ndarray,
    cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute slope and aspect from an elevation array.

    Pure function — testable without raster data.

    Args:
        elevation: 2D array of elevations in metres.
        cell_size_m: cell size in metres (assumed square cells).

    Returns:
        (slope_deg, aspect_deg) both in degrees.
        slope: 0 = flat, 90 = vertical.
        aspect: 0 = north, 90 = east, 180 = south, 270 = west.
                  Direction the slope faces (downhill). Flat cells -> -1.
    """
    if elevation.ndim != 2:
        raise ValueError("elevation must be a 2D array")

    # Gradient in z per metre (dz/dx, dz/dy). np.gradient returns
    # (d/drow, d/dcol); row increases southward, col eastward.
    dz_drow, dz_dcol = np.gradient(elevation.astype(float), cell_size_m)

    # dz/dx = dz/dcol (eastward), dz/dy = -dz/drow (northward, since row
    # increases southward)
    dz_dx = dz_dcol
    dz_dy = -dz_drow

    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    slope_deg = np.degrees(slope_rad)

    # Aspect: direction of steepest descent (downhill), compass degrees.
    # gradient points uphill; aspect = gradient direction + 180.
    aspect_rad = np.arctan2(-dz_dy, dz_dx)  # uphill, 0 = east, CCW
    aspect_deg = (90.0 - np.degrees(aspect_rad)) % 360.0  # uphill, 0 = north, CW
    aspect_downhill = (aspect_deg + 180.0) % 360.0  # downhill

    # Flat cells: slope ~ 0, aspect undefined -> set to -1
    flat = slope_deg < 0.01
    aspect_downhill[flat] = -1.0

    return slope_deg, aspect_downhill


def _fetch_elevations_batch(
    lats: list[float],
    lons: list[float],
) -> Optional[list[Optional[float]]]:
    """Fetch elevation for a batch of (lat, lon) points from OpenTopoData.

    Returns a list of elevations (metres) or None values for failed points,
    or None entirely if the request fails.
    """
    if not lats:
        return []

    locations = "|".join(f"{lat},{lon}" for lat, lon in zip(lats, lons))

    try:
        r = requests.get(
            OPENTOPO_BASE_URL,
            params={"locations": locations},
            timeout=30,
        )
        if r.status_code != 200:
            return None

        data = r.json()
        if data.get("status") != "OK":
            return None

        elevations: list[Optional[float]] = []
        for res in data.get("results", []):
            elevations.append(res.get("elevation"))
        return elevations

    except Exception:
        return None


def load_terrain_opentopo(
    rows: slice,
    cols: slice,
    transform,
    crs: str,
    cell_size_m: float,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Load elevation from OpenTopoData SRTM30m and derive slope/aspect.

    Fetches elevation at every grid cell centre in batches, then computes
    slope and aspect from the resulting elevation grid.

    Returns (slope_deg, aspect_deg) or None if OpenTopoData is unavailable
    or returns insufficient data.
    """
    n_rows = rows.stop - rows.start
    n_cols = cols.stop - cols.start

    # Compute WGS84 coordinates of every cell centre
    from pyproj import Transformer
    try:
        t_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    except Exception:
        return None

    cell_centres: list[tuple[float, float]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            cx, cy = transform * (c + 0.5, r + 0.5)  # affine transform
            lon, lat = t_wgs84.transform(cx, cy)
            cell_centres.append((lat, lon))

    # Fetch elevations in batches
    all_elevations: list[Optional[float]] = []
    for i in range(0, len(cell_centres), OPENTOPO_BATCH_SIZE):
        batch = cell_centres[i : i + OPENTOPO_BATCH_SIZE]
        batch_lats = [lc[0] for lc in batch]
        batch_lons = [lc[1] for lc in batch]
        batch_elevs = _fetch_elevations_batch(batch_lats, batch_lons)
        if batch_elevs is None:
            return None  # API failure — caller falls back to flat
        all_elevations.extend(batch_elevs)

    # Check that we have valid elevations for all cells
    if any(e is None for e in all_elevations):
        return None  # Some cells missing — don't produce partial terrain

    elevation = np.array(all_elevations, dtype=float).reshape(n_rows, n_cols)
    slope_deg, aspect_deg = compute_slope_aspect(elevation, cell_size_m)
    return slope_deg, aspect_deg


def load_terrain(
    rows: slice,
    cols: slice,
    transform,
    crs: str,
    cell_size_m: float,
) -> TerrainFields:
    """Load terrain for a raster window.

    Tries OpenTopoData SRTM30m first (free, no API key), then falls back
    to flat terrain (flagged in sources).
    """
    result = load_terrain_opentopo(rows, cols, transform, crs, cell_size_m)
    if result is not None:
        slope_deg, aspect_deg = result
        return TerrainFields(
            slope_deg=slope_deg.astype(float),
            aspect_deg=aspect_deg.astype(float),
            source_id=TERRAIN_SOURCE_ID_OPENTOPO,
            native_resolution_m=30,
            note=(
                "Elevation from OpenTopoData SRTM30m (~30 m resolution). "
                "Slope/aspect derived from the DEM grid. Free public API, "
                "no key required."
            ),
        )

    # Flat fallback: slope = 0, aspect = -1 (undefined)
    shape = (rows.stop - rows.start, cols.stop - cols.start)
    return TerrainFields(
        slope_deg=np.zeros(shape, dtype=float),
        aspect_deg=-np.ones(shape, dtype=float),
        source_id=TERRAIN_SOURCE_ID_NONE,
        native_resolution_m=None,
        note=(
            "No terrain source available (OpenTopoData API unreachable or "
            "returned missing data). Flat terrain placeholder — slope effects "
            "disabled."
        ),
    )
