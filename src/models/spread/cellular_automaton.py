"""Cellular automaton for wildfire spread (Model 2).

OWNER: B.

Cell states (see src/contracts.py):
    NON_FUEL = 0   # water, urban, bare rock — never burns
    UNBURNED = 1   # combustible, not yet ignited
    BURNING  = 2   # currently burning
    BURNED   = 3   # already burned, cannot re-ignite

8-neighbourhood. At each time step, every BURNING cell attempts to ignite its
UNBURNED neighbours. Ignition depends on the effective rate of spread (ROS)
from physics.py: a neighbour catches fire if ROS * time_step >= distance to that
neighbour (orthogonal = cell_size, diagonal = cell_size * sqrt(2)).

The simulation is deterministic for a fixed seed: neighbour processing order is
shuffled with a seeded RNG so results are reproducible but not biased by array
order.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from src.contracts import NON_FUEL, UNBURNED, BURNING, BURNED
from src.models.spread.physics import ros_m_per_min

# 8-neighbour offsets: (drow, dcol)
NEIGHBOURS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def _spread_direction_deg(drow: int, dcol: int) -> float:
    """Compass direction (degrees, TOWARD) from a cell to a neighbour.

    Row 0 is the north edge, so moving to a smaller row = north.
    0 = north, 90 = east, 180 = south, 270 = west.
    """
    # x = east (col), y = north (-row)
    x = float(dcol)
    y = float(-drow)
    # math.atan2(y, x): 0 = east, 90 = north. Convert to compass: 0 = north, 90 = east.
    math_deg = math.degrees(math.atan2(y, x))
    compass_deg = (90.0 - math_deg) % 360.0
    return compass_deg


def _distance_m(drow: int, dcol: int, cell_size_m: float) -> float:
    if drow == 0 or dcol == 0:
        return cell_size_m  # orthogonal
    return cell_size_m * 2**0.5  # diagonal


class CellularAutomaton:
    """Simple physics-informed cellular automaton for fire spread."""

    def __init__(
        self,
        fuel: np.ndarray,
        slope_deg: np.ndarray,
        aspect_deg: np.ndarray,
        wind_speed_ms: float,
        wind_dir_deg: float,
        relative_humidity_pct: float,
        cell_size_m: float,
        time_step_minutes: float,
        seed: int = 42,
    ) -> None:
        self.fuel = fuel
        self.slope_deg = slope_deg
        self.aspect_deg = aspect_deg
        self.wind_speed_ms = wind_speed_ms
        self.wind_dir_deg = wind_dir_deg
        self.relative_humidity_pct = relative_humidity_pct
        self.cell_size_m = cell_size_m
        self.time_step_minutes = time_step_minutes
        self.rng = np.random.default_rng(seed)

        self.n_rows, self.n_cols = fuel.shape
        # Pre-compute neighbour distances
        self._neighbour_dist = [_distance_m(dr, dc, cell_size_m) for dr, dc in NEIGHBOURS]
        self._neighbour_dir = [_spread_direction_deg(dr, dc) for dr, dc in NEIGHBOURS]

    def step(self, state: np.ndarray) -> np.ndarray:
        """Advance the automaton by one time step. Returns a new state array."""
        new_state = state.copy()
        burning_rows, burning_cols = np.where(state == BURNING)

        # Shuffle processing order with the seeded RNG for reproducibility
        order = self.rng.permutation(len(burning_rows))

        for idx in order:
            r = int(burning_rows[idx])
            c = int(burning_cols[idx])

            # This cell is done burning after the step
            new_state[r, c] = BURNED

            for (drow, dcol), dist, spread_dir in zip(
                NEIGHBOURS, self._neighbour_dist, self._neighbour_dir
            ):
                nr, nc = r + drow, c + dcol
                if not (0 <= nr < self.n_rows and 0 <= nc < self.n_cols):
                    continue
                if new_state[nr, nc] != UNBURNED:
                    continue

                # Effective ROS toward this neighbour
                ros = ros_m_per_min(
                    fuel_code=int(self.fuel[nr, nc]),
                    wind_speed_ms=self.wind_speed_ms,
                    wind_dir_from_deg=self.wind_dir_deg,
                    spread_dir_toward_deg=spread_dir,
                    slope_deg=float(self.slope_deg[nr, nc]),
                    aspect_deg=float(self.aspect_deg[nr, nc]),
                    relative_humidity_pct=self.relative_humidity_pct,
                )

                # Ignition if the fire front can cross the neighbour within this step
                if ros * self.time_step_minutes >= dist:
                    new_state[nr, nc] = BURNING

        return new_state
