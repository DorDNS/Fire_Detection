"""Link between the road travel time and the simulated fire size, and the nearest camera. No delay is invented here."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.contracts import HORIZONS_HOURS
from src.response.geo import nearest_index


def horizon_context(minutes: float, area_ha: Dict[int, float]) -> Optional[dict]:
    """First model horizon that is at or after the arrival time, and the simulated area at that horizon.

    The model only gives the area at +1, +3 and +6 h, so this is an upper bound of the size at arrival, not an
    interpolation. None if arrival is after the last horizon."""
    for h in sorted(HORIZONS_HOURS):
        if minutes <= h * 60.0 and h in area_ha:
            return {"horizon_h": h, "area_ha": float(area_ha[h])}
    return None


def nearest_camera(cameras: List[dict], lat: float, lon: float) -> Optional[dict]:
    if not cameras:
        return None
    i, d = nearest_index(np.array([c["lat"] for c in cameras]), np.array([c["lon"] for c in cameras]), lat, lon)
    return {"distance_m": d, **cameras[i]}
