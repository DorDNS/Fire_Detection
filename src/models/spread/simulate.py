"""OWNER: B. Public interface of Model 2. Keep this signature stable."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Sequence, Tuple
import uuid

import numpy as np

from src.contracts import (
    BURNING,
    HORIZONS_HOURS,
    LocalInputs,
    SimulationResult,
)
from src.models.spread.cellular_automaton import (
    BURNED,
    CellularAutomaton,
    NON_FUEL,
    UNBURNED,
)
from src.config.settings import load_simulation_config


def _config() -> dict:
    return load_simulation_config()


def simulate(
    inputs: LocalInputs,
    ignition_rowcol: Tuple[int, int],
    horizons_hours: Sequence[int] = HORIZONS_HOURS,
    seed: Optional[int] = 42,
    start_time_utc: Optional[str] = None,
) -> SimulationResult:
    """Simulate the spread from one ignition cell. Must be reproducible for a given seed.

    Must work with synthetic inputs (B builds them in src/models/spread/synthetic.py) and
    with real inputs from src.data.local_inputs.load_local_inputs() without any change.
    """
    cfg = _config()
    time_step_minutes = float(cfg["time_step_minutes"])

    # Validate inputs
    inputs.validate()
    n_rows, n_cols = inputs.grid.shape
    r0, c0 = ignition_rowcol
    if not (0 <= r0 < n_rows and 0 <= c0 < n_cols):
        raise ValueError(
            f"ignition_rowcol {ignition_rowcol} outside grid shape {(n_rows, n_cols)}"
        )
    if inputs.fuel[r0, c0] == NON_FUEL:
        raise ValueError("ignition cell is NON_FUEL and cannot start a fire")

    # Normalize horizons
    horizons = tuple(sorted(int(h) for h in horizons_hours))
    for h in horizons:
        if h not in HORIZONS_HOURS:
            raise ValueError(f"horizon {h}h not in {HORIZONS_HOURS}")

    # Start time
    if start_time_utc is None:
        start_time_utc = datetime.now(timezone.utc).isoformat()

    # Initial state
    state = np.full((n_rows, n_cols), UNBURNED, dtype=int)
    state[inputs.fuel == NON_FUEL] = NON_FUEL
    state[r0, c0] = BURNING

    automaton = CellularAutomaton(
        fuel=inputs.fuel,
        slope_deg=inputs.slope_deg,
        aspect_deg=inputs.aspect_deg,
        wind_speed_ms=inputs.wind_speed_ms,
        wind_dir_deg=inputs.wind_dir_deg,
        relative_humidity_pct=inputs.relative_humidity_pct,
        cell_size_m=inputs.grid.cell_size_m,
        time_step_minutes=time_step_minutes,
        seed=seed if seed is not None else 42,
    )

    # Maximum horizon determines total simulation time
    max_horizon_h = max(horizons)
    total_minutes = max_horizon_h * 60.0
    n_steps = int(total_minutes / time_step_minutes)

    # Record affected mask at each horizon
    affected: dict[int, np.ndarray] = {}
    steps_per_horizon = {
        h: int(h * 60.0 / time_step_minutes) for h in horizons
    }

    horizon_idx = 0
    for step in range(1, n_steps + 1):
        state = automaton.step(state)
        # After each step, check if we reached a horizon
        while (
            horizon_idx < len(horizons)
            and step >= steps_per_horizon[horizons[horizon_idx]]
        ):
            h = horizons[horizon_idx]
            affected[h] = (state == BURNING) | (state == BURNED)
            horizon_idx += 1

    # Ensure every requested horizon has a mask (in case of zero steps)
    for h in horizons:
        if h not in affected:
            affected[h] = (state == BURNING) | (state == BURNED)

    # Compute affected area in hectares per horizon
    cell_area_ha = inputs.grid.cell_area_ha
    area_ha: dict[int, float] = {
        h: float(affected[h].sum() * cell_area_ha) for h in horizons
    }

    # Dominant direction of spread per horizon (toward degrees)
    dominant_direction: dict[int, Optional[float]] = {}
    for h in horizons:
        mask = affected[h]
        if not mask.any():
            dominant_direction[h] = None
            continue
        # Centroid of affected cells
        rows, cols = np.where(mask)
        centroid_row = float(rows.mean())
        centroid_col = float(cols.mean())
        dr = centroid_row - float(r0)
        dc = centroid_col - float(c0)
        # Convert to compass direction TOWARD: x=east(col), y=north(-row)
        import math
        deg = (math.degrees(math.atan2(-dr, dc)) + 360.0) % 360.0
        dominant_direction[h] = deg

    result = SimulationResult(
        simulation_id=str(uuid.uuid4()),
        start_time_utc=start_time_utc,
        territory_id=inputs.grid.territory_id,
        grid_resolution_m=inputs.grid.cell_size_m,
        ignition_rowcol=(r0, c0),
        affected=affected,
        area_ha=area_ha,
        dominant_direction_deg=dominant_direction,
        parameters={
            "ros_base_m_per_min": cfg["ros_base_m_per_min"],
            "time_step_minutes": time_step_minutes,
            "wind_speed_ms": inputs.wind_speed_ms,
            "wind_dir_deg": inputs.wind_dir_deg,
            "relative_humidity_pct": inputs.relative_humidity_pct,
            "temperature_c": inputs.temperature_c,
            "seed": seed if seed is not None else 42,
        },
        sources=dict(inputs.sources),
        method="physics_informed_cellular_automaton",
        limitations=[
            "simplified spread model, not calibrated",
            "not a Navier–Stokes / CFD solve",
            "no crown fire, embers, or firebreak representation",
        ],
    )
    result.validate()
    return result
