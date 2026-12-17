"""Synthetic LocalInputs generator for Model 2.

OWNER: B.

Generates a LocalInputs object (forest, non-combustible road, slope, wind,
humidity) used for tests and for the page-03 demo before real data loaders are
ready. No network access, no real data — fully deterministic for a fixed seed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.contracts import LocalInputs, NON_FUEL
from src.utils.geo import LocalGrid, make_local_grid


@dataclass
class SyntheticConfig:
    seed: int = 42
    territory_id: str = "FR"
    lon: float = -0.58
    lat: float = 44.84
    half_size_km: float = 4.0
    cell_size_m: float = 250.0
    wind_speed_ms: float = 5.0
    wind_dir_from_deg: float = 270.0  # from west -> pushes toward east
    temperature_c: float = 30.0
    relative_humidity_pct: float = 25.0
    precip_mm_24h: float = 0.0
    fuel_fraction: float = 0.75       # share of cells that are combustible
    non_fuel_road: bool = True        # horizontal non-fuel stripe across the grid
    slope_max_deg: float = 15.0


def generate_inputs(cfg: SyntheticConfig | None = None) -> LocalInputs:
    """Build a deterministic synthetic LocalInputs for a local grid."""
    if cfg is None:
        cfg = SyntheticConfig()

    rng = np.random.default_rng(cfg.seed)
    grid = make_local_grid(
        cfg.lon, cfg.lat,
        territory_id=cfg.territory_id,
        half_size_km=cfg.half_size_km,
        cell_size_m=cfg.cell_size_m,
    )
    n_rows, n_cols = grid.shape

    # Fuel map: 1 = forest (combustible), 0 = non-fuel
    fuel = (rng.random((n_rows, n_cols)) < cfg.fuel_fraction).astype(int)
    # Ensure at least some fuel exists
    fuel[fuel == 0] = 1
    fuel[0, 0] = NON_FUEL  # a corner of non-fuel for testing

    if cfg.non_fuel_road:
        # Horizontal non-fuel stripe (a road) across the middle
        road_row = n_rows // 2
        fuel[road_row, :] = NON_FUEL

    # Slope (degrees) and aspect (degrees): gentle random terrain
    slope_deg = (rng.random((n_rows, n_cols)) * cfg.slope_max_deg).astype(float)
    aspect_deg = (rng.random((n_rows, n_cols)) * 360.0).astype(float)

    return LocalInputs(
        grid=grid,
        fuel=fuel,
        slope_deg=slope_deg,
        aspect_deg=aspect_deg,
        wind_speed_ms=cfg.wind_speed_ms,
        wind_dir_deg=cfg.wind_dir_from_deg,
        temperature_c=cfg.temperature_c,
        relative_humidity_pct=cfg.relative_humidity_pct,
        precip_mm_24h=cfg.precip_mm_24h,
        sources={
            "fuel": "synthetic",
            "terrain": "synthetic",
            "weather": "synthetic",
        },
    )


def demo_inputs() -> LocalInputs:
    """Convenience: a ready-to-use synthetic LocalInputs for the demo."""
    return generate_inputs()
