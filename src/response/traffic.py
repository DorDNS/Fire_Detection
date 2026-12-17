"""Time-of-day speed factors.

IMPORTANT: this is an ILLUSTRATIVE PROFILE, not measured traffic. No open national hourly traffic dataset was
found or verified for this project. The numbers below are assumptions chosen only to show the effect of the hour on a
travel time, and must be replaced by real data before any claim about real conditions."""
from __future__ import annotations

# Share of free-flow speed kept by the most sensitive roads, per hour of the day (0 to 23).
HOURLY_SPEED_SHARE = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 0.98, 6: 0.92, 7: 0.75, 8: 0.65, 9: 0.80,
                      10: 0.90, 11: 0.90, 12: 0.85, 13: 0.88, 14: 0.90, 15: 0.88, 16: 0.82, 17: 0.68, 18: 0.65,
                      19: 0.80, 20: 0.92, 21: 0.98, 22: 1.0, 23: 1.0}
# How much each road class follows that profile (1 = fully, 0 = not at all).
CLASS_SENSITIVITY = {"motorway": 0.7, "trunk": 0.8, "primary": 1.0, "secondary": 1.0, "tertiary": 0.9,
                     "unclassified": 0.6, "residential": 0.5}


def base_class(highway: str) -> str:
    return highway[:-5] if highway.endswith("_link") else highway


def speed_factor(highway: str, hour: int) -> float:
    """Multiplier (0 to 1) applied to the free-flow speed of a road class at an hour."""
    share = HOURLY_SPEED_SHARE[int(hour) % 24]
    sens = CLASS_SENSITIVITY.get(base_class(highway), 0.8)
    return 1.0 - sens * (1.0 - share)
