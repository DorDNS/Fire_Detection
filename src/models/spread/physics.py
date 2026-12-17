"""Physics-informed Rate-of-Spread (ROS) factors for Model 2.

OWNER: B.

Implements the simplified, bounded ROS formula from the architecture document
(section 6.4):

    ROS = ROS_base x F_fuel x F_wind x F_slope x F_moisture

This is a pedagogical approximation inspired by fire-behaviour factors; it is
NOT a Rothermel implementation and NOT a Navier–Stokes / CFD solve. All factors
are bounded per configs/simulation.yaml.

Wind direction convention (see src/contracts.py): wind_dir_deg is METEOROLOGICAL
— the direction the wind comes FROM. A wind from the west (270) pushes the fire
toward the east (90).
"""
from __future__ import annotations

import math

from src.config.settings import load_simulation_config


def _config() -> dict:
    return load_simulation_config()


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# ESA WorldCover v100 land cover class -> fuel factor mapping.
# Different vegetation types burn at different rates:
# - Forest/tree cover: highest fuel load, fastest spread
# - Shrubland: high but less than forest
# - Grassland: medium, burns fast but low fuel load
# - Cropland: medium-low
# - Wetland/moss: low, high moisture content slows spread
# - Built-up/urban: small but non-zero factor — urban areas CAN burn
#   but fire spreads very slowly and is easier to contain
# - Water/bare/snow: non-combustible (0.0) — true firebreak
FUEL_FACTOR_MAP = {
    0:  0.15,   # NON_FUEL / built-up — urban CAN burn but slowly
    10: 1.4,    # Tree cover (forest) — highest fuel load
    20: 1.1,    # Shrubland
    30: 0.9,    # Grassland
    40: 0.8,    # Cropland
    50: 0.15,   # Built-up — low fuel load, slow burn
    60: 0.0,    # Bare/sparse vegetation — non-combustible
    70: 0.0,    # Snow and ice — non-combustible
    80: 0.0,    # Permanent water bodies — non-combustible
    90: 0.4,    # Herbaceous wetland — high moisture, slow burn
    95: 1.0,    # Mangroves
    100: 0.6,   # Moss and lichen — low fuel load
}


def fuel_factor(fuel_code: int) -> float:
    """Combustible factor for a cell fuel code.

    Different ESA WorldCover land cover classes burn at different rates.
    Forest (class 10) spreads fastest; wetland (class 90) burns slowest.
    Built-up/urban (class 0, 50) can burn but with low factor (0.15),
    meaning fire spreads slowly through urban areas and is easier to contain.
    Non-combustible classes (water, bare, snow) -> 0.0.

    Bounded by configs/simulation.yaml factor_bounds.fuel.
    """
    bounds = _config()["factor_bounds"]["fuel"]
    raw = FUEL_FACTOR_MAP.get(int(fuel_code), 1.0)
    return _clamp(raw, bounds[0], bounds[1])


def wind_factor(
    wind_speed_ms: float,
    wind_dir_from_deg: float,
    spread_dir_toward_deg: float,
) -> float:
    """Wind factor for spread in a given direction.

    wind_dir_from_deg: meteorological direction the wind comes FROM.
    spread_dir_toward_deg: compass direction of spread (TOWARD), 0 = north.

    The wind pushes the fire toward (wind_dir_from + 180) mod 360. Spread
    aligned with the push gets the maximum boost; spread against the wind gets
    the minimum. Bounded by config [0.5, 6.0].
    """
    bounds = _config()["factor_bounds"]["wind"]
    ros_base = _config()["ros_base_m_per_min"]

    # Direction the wind pushes TOWARD (degrees)
    push_toward = (wind_dir_from_deg + 180.0) % 360.0

    # Angular difference between spread direction and wind push direction
    delta = abs((spread_dir_toward_deg - push_toward + 180.0) % 360.0 - 180.0)
    # delta in [0, 180]: 0 = downwind (max boost), 180 = upwind (min boost)

    # Cosine-based alignment: 1.0 downwind, 0.0 crosswind, -1.0 upwind
    alignment = math.cos(math.radians(delta))

    # Map alignment [-1, 1] -> factor within bounds. Higher wind speed -> stronger effect.
    raw = 1.0 + (wind_speed_ms / max(ros_base, 0.1)) * 0.5 * alignment
    return _clamp(raw, bounds[0], bounds[1])


def slope_factor(
    slope_deg: float,
    aspect_deg: float,
    spread_dir_toward_deg: float,
) -> float:
    """Slope factor for spread in a given direction.

    Fire spreads faster uphill and slower downhill. aspect_deg is the direction
    the slope faces (downhill direction). Spreading opposite to aspect = uphill
    (boost); spreading along aspect = downhill (reduction). Bounded by config
    [0.5, 4.0].
    """
    bounds = _config()["factor_bounds"]["slope"]

    # Angular difference between spread direction and aspect (downhill direction)
    delta = abs((spread_dir_toward_deg - aspect_deg + 180.0) % 360.0 - 180.0)
    # delta in [0, 180]: 0 = spreading downhill, 180 = spreading uphill

    # Slope steepness as a gentle multiplier (degrees -> factor)
    steepness = math.tan(math.radians(abs(slope_deg)))
    # Fire spreads faster uphill (delta ~ 180) and slower downhill (delta ~ 0)
    raw = 1.0 - steepness * math.cos(math.radians(delta))
    return _clamp(raw, bounds[0], bounds[1])


def moisture_factor(relative_humidity_pct: float) -> float:
    """Moisture factor: high relative humidity slows spread.

    Bounded by config [0.0, 1.0]. At 0% humidity -> 1.0 (no slowing). At 100%
    -> 0.0 (spread suppressed). Linear interpolation.
    """
    bounds = _config()["factor_bounds"]["moisture"]
    raw = 1.0 - (relative_humidity_pct / 100.0)
    return _clamp(raw, bounds[0], bounds[1])


def ros_m_per_min(
    fuel_code: int,
    wind_speed_ms: float,
    wind_dir_from_deg: float,
    spread_dir_toward_deg: float,
    slope_deg: float,
    aspect_deg: float,
    relative_humidity_pct: float,
) -> float:
    """Effective rate of spread in m/min for one neighbour direction.

    ROS = ROS_base x F_fuel x F_wind x F_slope x F_moisture.
    """
    cfg = _config()
    ros_base = cfg["ros_base_m_per_min"]
    return (
        ros_base
        * fuel_factor(fuel_code)
        * wind_factor(wind_speed_ms, wind_dir_from_deg, spread_dir_toward_deg)
        * slope_factor(slope_deg, aspect_deg, spread_dir_toward_deg)
        * moisture_factor(relative_humidity_pct)
    )
