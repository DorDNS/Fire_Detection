"""OWNER: B. Public interface of the data layer. Keep this signature stable."""
from __future__ import annotations

from src.contracts import LocalInputs
from src.utils.geo import LocalGrid


def load_local_inputs(grid: LocalGrid, start_time_utc: str) -> LocalInputs:
    """Build the inputs of Model 2 for a local grid and a start time.

    Fuel proxy, terrain and weather come from configs/data_sources.yaml. Every source id must
    be written in LocalInputs.sources. Missing data must raise a clear error or be flagged in
    sources, never silently invented. Coarse data (weather ~9 km) must not be presented as fine.
    """
    raise NotImplementedError("B: implement loaders (weather, fuel proxy, DEM)")
