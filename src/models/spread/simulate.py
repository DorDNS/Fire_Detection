"""OWNER: B. Public interface of Model 2. Keep this signature stable."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from src.contracts import HORIZONS_HOURS, LocalInputs, SimulationResult


def simulate(inputs: LocalInputs, ignition_rowcol: Tuple[int, int],
             horizons_hours: Sequence[int] = HORIZONS_HOURS, seed: Optional[int] = 42,
             start_time_utc: Optional[str] = None) -> SimulationResult:
    """Simulate the spread from one ignition cell. Must be reproducible for a given seed.

    Must work with synthetic inputs (B builds them in src/models/spread/synthetic.py) and
    with real inputs from src.data.local_inputs.load_local_inputs() without any change.
    """
    raise NotImplementedError("B: implement the cellular automaton")
