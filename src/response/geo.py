"""Small geometry helpers (WGS84, metres)."""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

EARTH_R = 6371008.8


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def bbox_around(lat: float, lon: float, half_km: float) -> Tuple[float, float, float, float]:
    """(south, west, north, east) of a square of side 2 * half_km around the point."""
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * max(math.cos(math.radians(lat)), 0.01))
    return (lat - dlat, lon - dlon, lat + dlat, lon + dlon)


def bbox_area_km2(bbox: Sequence[float]) -> float:
    s, w, n, e = bbox
    return abs(n - s) * 111.32 * abs(e - w) * 111.32 * math.cos(math.radians((n + s) / 2))


def nearest_index(lats: np.ndarray, lons: np.ndarray, lat: float, lon: float) -> Tuple[int, float]:
    """Index of the closest point and its distance in metres (equirectangular, fine below ~50 km)."""
    if len(lats) == 0:
        return -1, float("inf")
    k = math.cos(math.radians(lat))
    d = np.hypot((lats - lat) * 111320.0, (lons - lon) * 111320.0 * k)
    i = int(np.argmin(d))
    return i, float(d[i])
