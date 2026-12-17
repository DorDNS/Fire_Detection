"""Bounding box (WGS84) of the affected cells of a grid."""
from __future__ import annotations

import numpy as np

from src.utils.geo import to_wgs84


def footprint_bbox(grid, mask, margin_deg: float = 0.002):
    """(south, west, north, east) around the True cells of mask."""
    rows, cols = np.where(mask)
    if len(rows) == 0:
        raise ValueError("empty zone")
    cs = grid.cell_size_m
    x0, x1 = grid.x_min + cols.min() * cs, grid.x_min + (cols.max() + 1) * cs
    y1, y0 = grid.y_max - rows.min() * cs, grid.y_max - (rows.max() + 1) * cs
    pts = [to_wgs84(x, y, grid.territory_id) for x in (x0, x1) for y in (y0, y1)]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    return (min(lats) - margin_deg, min(lons) - margin_deg, max(lats) + margin_deg, max(lons) + margin_deg)
