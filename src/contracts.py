"""Shared data contracts between the three work packages.

RULE: this file is the ONLY thing shared between A (detection), B (spread) and C (data/app).
Change it only through a pull request announced to the whole team.

Conventions (frozen):
- wind_dir_deg is METEOROLOGICAL: the direction the wind comes FROM, in degrees (0 = from north,
  90 = from east). A wind from the west (270) pushes the fire towards the east.
- All times are UTC, ISO-8601 strings.
- fuel codes: 0 = NON_FUEL (water, urban, bare rock), 1..N = combustible classes.
- Arrays are (n_rows, n_cols), row 0 = north edge, same layout as LocalGrid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.geo import LocalGrid

# Cell states of the cellular automaton (architecture document, section 6.3)
NON_FUEL, UNBURNED, BURNING, BURNED = 0, 1, 2, 3
CELL_STATE_NAMES = {0: "NON_FUEL", 1: "UNBURNED", 2: "BURNING", 3: "BURNED"}

HORIZONS_HOURS = (1, 3, 6)


@dataclass
class LocalInputs:
    """Everything Model 2 needs for one local zone. Produced by C (real data) or B (synthetic)."""

    grid: LocalGrid
    fuel: np.ndarray            # int codes, 0 = NON_FUEL
    slope_deg: np.ndarray       # float, degrees
    aspect_deg: np.ndarray      # float, degrees, direction the slope faces
    wind_speed_ms: float
    wind_dir_deg: float         # meteorological: direction wind comes FROM
    temperature_c: float
    relative_humidity_pct: float
    precip_mm_24h: float = 0.0
    soil_moisture: Optional[float] = None
    sources: Dict[str, str] = field(default_factory=dict)  # e.g. {"weather": "open_meteo_era5"}

    def validate(self) -> None:
        shape = self.grid.shape
        for name in ("fuel", "slope_deg", "aspect_deg"):
            arr = getattr(self, name)
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
        if not (0 <= self.relative_humidity_pct <= 100):
            raise ValueError("relative_humidity_pct must be in [0, 100]")
        if self.wind_speed_ms < 0:
            raise ValueError("wind_speed_ms must be >= 0")
        if not (0 <= self.wind_dir_deg < 360):
            raise ValueError("wind_dir_deg must be in [0, 360)")


@dataclass
class SimulationResult:
    """Output of Model 2. Produced by B."""

    simulation_id: str
    start_time_utc: str
    territory_id: str
    grid_resolution_m: float
    ignition_rowcol: Tuple[int, int]
    affected: Dict[int, np.ndarray]       # horizon (1, 3, 6) -> boolean mask (BURNING or BURNED)
    area_ha: Dict[int, float]             # horizon -> affected area in hectares
    dominant_direction_deg: Dict[int, Optional[float]]  # direction of spread (towards), degrees
    parameters: Dict[str, float]
    sources: Dict[str, str]
    method: str = "physics_informed_cellular_automaton"
    limitations: List[str] = field(default_factory=lambda: ["simplified spread model, not calibrated"])

    def validate(self) -> None:
        for h in HORIZONS_HOURS:
            if h not in self.affected or h not in self.area_ha:
                raise ValueError(f"missing horizon {h}")
        # A fire can only grow: the 3 h zone must contain the 1 h zone, etc.
        if not (self.affected[1] <= self.affected[3]).all() or not (self.affected[3] <= self.affected[6]).all():
            raise ValueError("affected zones must be nested across horizons")


# Detection output: one dict per detection, following the observation contract (11.1)
# built by src.utils.provenance.fire_observation(), plus these two extra keys:
#   "bbox_xyxy": [x1, y1, x2, y2] in pixels, "image_size": [width, height]
DETECTION_EXTRA_KEYS = ("bbox_xyxy", "image_size")


def make_detection(observation: dict, bbox_xyxy: List[float], image_size: Tuple[int, int]) -> dict:
    d = dict(observation)
    d["bbox_xyxy"] = [float(v) for v in bbox_xyxy]
    d["image_size"] = [int(image_size[0]), int(image_size[1])]
    return d
