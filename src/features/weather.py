"""Weather feature builder for Model 2 (OWNER: B).

Fetches weather from Open-Meteo (ERA5-Land based reanalysis API).
Native resolution ~9 km: values are representative of the grid cell, NOT
fine-scale local weather. Never presented as high-resolution.

Variables: temperature_2m, relative_humidity_2m, wind_speed_10m,
wind_direction_10m, precipitation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests

from src.config.settings import get_territory


OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_SOURCE_ID = "open_meteo_era5"
WEATHER_NATIVE_RESOLUTION_KM = 9  # approx, per data_sources.yaml

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]


@dataclass(frozen=True)
class WeatherValues:
    temperature_c: float
    relative_humidity_pct: float
    wind_speed_ms: float
    wind_dir_deg: float  # meteorological: direction wind comes FROM
    precip_mm_24h: float
    timestamp_utc: str


def _nearest_hour_iso(dt: datetime) -> str:
    """Round a UTC datetime down to the nearest hour, ISO-8601."""
    floored = dt.replace(minute=0, second=0, microsecond=0)
    return floored.isoformat().replace("+00:00", "Z")


def fetch_weather(
    lat: float,
    lon: float,
    start_time_utc: str | None,
) -> WeatherValues:
    """Fetch weather for one point from Open-Meteo.

    If start_time_utc is provided, fetches historical data for that date using
    the past_days parameter (Open-Meteo's start_date/end_date only works for
    forecast range; older dates require past_days).

    If start_time_utc is None, fetches the most recent/current weather.

    Raises a clear error if the request fails or data is missing — never
    invents values.
    """
    if start_time_utc is None:
        # Most recent/current weather
        try:
            resp = requests.get(
                OPEN_METEO_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current_weather": True,
                    "timezone": "UTC",
                },
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Open-Meteo request failed for ({lat}, {lon}): {exc}"
            ) from exc

        data = resp.json()
        cur = data.get("current_weather", {})
        if not cur:
            raise RuntimeError(
                f"Open-Meteo returned no current weather for ({lat}, {lon})"
            )

        return WeatherValues(
            temperature_c=float(cur.get("temperature", 0.0)),
            relative_humidity_pct=float(cur.get("relativehumidity", 0.0)),
            wind_speed_ms=float(cur.get("windspeed", 0.0)),
            wind_dir_deg=float(cur.get("winddirection", 0.0)),
            precip_mm_24h=float(cur.get("precipitation", 0.0)),
            timestamp_utc=str(cur.get("time", "")),
        )

    # Historical data for a specific date
    try:
        requested = datetime.fromisoformat(start_time_utc.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid start_time_utc '{start_time_utc}': {exc}") from exc
    if requested.tzinfo is None:
        requested = requested.replace(tzinfo=timezone.utc)

    # Calculate how many days back to request
    today = datetime.now(timezone.utc).date()
    requested_date = requested.date()
    past_days = (today - requested_date).days + 2  # +2 for safety margin
    if past_days < 1:
        past_days = 1
    if past_days > 93:
        raise RuntimeError(
            f"Open-Meteo limitation: can only fetch weather for the last 93 days. "
            f"Requested date {requested_date.isoformat()} is {(today - requested_date).days} days ago. "
            f"Please select a date within the last 93 days or leave empty for most recent data."
        )

    try:
        resp = requests.get(
            OPEN_METEO_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": ",".join(WEATHER_VARIABLES),
                "past_days": past_days,
                "timezone": "UTC",
            },
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Open-Meteo request failed for ({lat}, {lon}): {exc}"
        ) from exc

    data = resp.json()
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        raise RuntimeError(
            f"Open-Meteo returned no hourly data for ({lat}, {lon})"
        )

    # Find the index of the time closest to requested
    best_idx = None
    best_diff = None
    for i, t in enumerate(times):
        try:
            t_dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
        except ValueError:
            continue
        if t_dt.tzinfo is None:
            t_dt = t_dt.replace(tzinfo=timezone.utc)
        diff = abs((t_dt - requested).total_seconds())
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_idx = i

    if best_idx is None:
        raise RuntimeError(
            f"Could not parse Open-Meteo time axis for ({lat}, {lon})"
        )

    def _get(name: str) -> float:
        vals = hourly.get(name, [])
        if best_idx >= len(vals) or vals[best_idx] is None:
            raise RuntimeError(
                f"Open-Meteo missing variable '{name}' for ({lat}, {lon})"
            )
        return float(vals[best_idx])

    precip_hourly = _get("precipitation")
    precip_mm_24h = precip_hourly

    return WeatherValues(
        temperature_c=_get("temperature_2m"),
        relative_humidity_pct=_get("relative_humidity_2m"),
        wind_speed_ms=_get("wind_speed_10m"),
        wind_dir_deg=_get("wind_direction_10m"),
        precip_mm_24h=precip_mm_24h,
        timestamp_utc=times[best_idx],
    )


def build_weather_fields(
    lat: float,
    lon: float,
    start_time_utc: str | None,
    shape: tuple[int, int],
) -> tuple[float, float, float, float, float, dict[str, str]]:
    """Build scalar weather fields broadcast to the whole grid.

    Since weather is ~9 km resolution, the same values apply to every cell
    in a local grid (default 10 km half-size = 20 km across, comparable to
    the weather pixel). We deliberately do NOT downscale.

    Returns:
        temperature_c, relative_humidity_pct, wind_speed_ms, wind_dir_deg,
        precip_mm_24h, sources dict
    """
    w = fetch_weather(lat, lon, start_time_utc)
    sources = {
        "weather": WEATHER_SOURCE_ID,
        "weather_resolution_km": str(WEATHER_NATIVE_RESOLUTION_KM),
        "weather_timestamp_utc": w.timestamp_utc,
    }
    return (
        w.temperature_c,
        w.relative_humidity_pct,
        w.wind_speed_ms,
        w.wind_dir_deg,
        w.precip_mm_24h,
        sources,
    )
