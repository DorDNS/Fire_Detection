"""Model 2 — Fire Spread Estimation (OWNER: B).

Public interface:
    simulate(inputs, ignition_rowcol, horizons_hours, seed, start_time_utc)
    load_local_inputs(grid, start_time_utc)   # in src.data.local_inputs
"""
from __future__ import annotations

from src.models.spread.simulate import simulate
from src.models.spread.synthetic import SyntheticConfig, generate_inputs, demo_inputs

__all__ = ["simulate", "SyntheticConfig", "generate_inputs", "demo_inputs"]
