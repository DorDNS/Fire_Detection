"""Geospatial helpers. Every metric computation uses the CRS of the territory."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyproj import Transformer

from src.config.settings import Territory, get_territory, load_grid_config

WGS84 = "EPSG:4326"


def _transformer(src: str, dst: str) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def to_projected(lon: float, lat: float, territory_id: str) -> tuple[float, float]:
    t = get_territory(territory_id)
    x, y = _transformer(WGS84, t.crs_projected).transform(lon, lat)
    return float(x), float(y)


def to_wgs84(x: float, y: float, territory_id: str) -> tuple[float, float]:
    t = get_territory(territory_id)
    lon, lat = _transformer(t.crs_projected, WGS84).transform(x, y)
    return float(lon), float(lat)


def in_bbox(lon: float, lat: float, territory: Territory) -> bool:
    lon_min, lat_min, lon_max, lat_max = territory.bbox_wgs84
    return lon_min <= lon <= lon_max and lat_min <= lat <= lat_max


def find_territory(lon: float, lat: float) -> str | None:
    """Territory id whose bbox contains the point (smallest bbox wins: Corsica before Hexagone)."""
    from src.config.settings import load_territories

    hits = [t for t in load_territories().values() if in_bbox(lon, lat, t)]
    if not hits:
        return None

    def area(t: Territory) -> float:
        a, b, c, d = t.bbox_wgs84
        return (c - a) * (d - b)

    return min(hits, key=area).territory_id


@dataclass(frozen=True)
class LocalGrid:
    """Square local grid around a point, in the territory's projected CRS."""

    territory_id: str
    crs: str
    x_min: float  # west edge (metres)
    y_max: float  # north edge (metres)
    cell_size_m: float
    n_rows: int
    n_cols: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_rows, self.n_cols

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        x = self.x_min + (col + 0.5) * self.cell_size_m
        y = self.y_max - (row + 0.5) * self.cell_size_m
        return x, y

    def xy_to_rowcol(self, x: float, y: float) -> tuple[int, int]:
        col = int(np.floor((x - self.x_min) / self.cell_size_m))
        row = int(np.floor((self.y_max - y) / self.cell_size_m))
        return row, col

    def contains(self, row: int, col: int) -> bool:
        return 0 <= row < self.n_rows and 0 <= col < self.n_cols

    def lonlat_to_rowcol(self, lon: float, lat: float) -> tuple[int, int]:
        x, y = to_projected(lon, lat, self.territory_id)
        return self.xy_to_rowcol(x, y)

    @property
    def cell_area_ha(self) -> float:
        return self.cell_size_m**2 / 10_000.0


def make_local_grid(
    lon: float,
    lat: float,
    territory_id: str | None = None,
    half_size_km: float | None = None,
    cell_size_m: float | None = None,
) -> LocalGrid:
    """Build a local grid centered on (lon, lat). Territory is inferred if not given."""
    cfg = load_grid_config()["local_simulation"]
    half_size_km = half_size_km if half_size_km is not None else cfg["default_half_size_km"]
    cell_size_m = cell_size_m if cell_size_m is not None else cfg["default_cell_size_m"]
    if cell_size_m < cfg["min_cell_size_m"]:
        raise ValueError(f"cell_size_m must be >= {cfg['min_cell_size_m']}")
    if territory_id is None:
        territory_id = find_territory(lon, lat)
        if territory_id is None:
            raise ValueError(f"Point ({lon}, {lat}) is outside every configured territory")
    t = get_territory(territory_id)
    cx, cy = to_projected(lon, lat, territory_id)
    half_m = half_size_km * 1000.0
    n = int(round(2 * half_m / cell_size_m))
    return LocalGrid(
        territory_id=territory_id,
        crs=t.crs_projected,
        x_min=cx - n * cell_size_m / 2,
        y_max=cy + n * cell_size_m / 2,
        cell_size_m=float(cell_size_m),
        n_rows=n,
        n_cols=n,
    )


def tile_id(x: float, y: float, territory_id: str, tile_size_km: float | None = None) -> str:
    """Stable tile identifier from projected coordinates."""
    size = (tile_size_km or load_grid_config()["tiling"]["tile_size_km"]) * 1000.0
    return f"{territory_id}_{int(np.floor(x / size))}_{int(np.floor(y / size))}_{int(size / 1000)}km"
