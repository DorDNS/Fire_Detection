"""Tests for the Model 2 data layer (OWNER: B).

No network access: weather, fuel and terrain loaders are mocked.
Pure functions (fuel mapping, slope/aspect) are tested directly.
"""
from __future__ import annotations

from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from src.contracts import LocalInputs, NON_FUEL, UNBURNED
from src.data.local_inputs import load_local_inputs, _grid_center_wgs84
from src.features.weather import build_weather_fields
from src.features.vegetation import map_worldcover_to_fuel
from src.features.terrain import compute_slope_aspect
from src.utils.geo import make_local_grid


# ---------------------------------------------------------------------------
# Pure function: fuel mapping
# ---------------------------------------------------------------------------

def test_map_worldcover_to_fuel_non_fuel_classes():
    arr = np.array([
        [10, 20, 30],   # tree, shrub, grass -> keep original ESA codes
        [50, 60, 70],   # built-up, bare, snow -> non-fuel
        [80, 90, 100],  # water -> non-fuel, wetland/moss -> keep ESA codes
    ])
    fuel = map_worldcover_to_fuel(arr)
    expected = np.array([
        [10, 20, 30],
        [0, 0, 0],
        [0, 90, 100],
    ])
    np.testing.assert_array_equal(fuel, expected)


def test_map_worldcover_to_fuel_unknown_class_is_combustible():
    # Classes not in the non-fuel set keep their original code (combustible if non-zero)
    arr = np.array([[999, 1], [2, 3]])
    fuel = map_worldcover_to_fuel(arr)
    assert (fuel != 0).all()  # all non-zero = combustible


# ---------------------------------------------------------------------------
# Pure function: slope / aspect
# ---------------------------------------------------------------------------

def test_compute_slope_aspect_flat():
    elev = np.ones((5, 5), dtype=float) * 100.0
    slope, aspect = compute_slope_aspect(elev, cell_size_m=250.0)
    assert (slope < 0.01).all()
    assert (aspect == -1.0).all()  # flat -> aspect undefined


def test_compute_slope_aspect_inclined_plane():
    # Plane sloping upward to the east: elevation increases with col
    cols = np.arange(10, dtype=float) * 10.0  # 0, 10, 20, ... metres
    elev = np.tile(cols, (5, 1))  # 5 rows, same across rows
    slope, aspect = compute_slope_aspect(elev, cell_size_m=250.0)
    # Slope should be > 0 (inclined)
    assert (slope > 0.5).all()
    # Aspect downhill = west (270), since elevation increases eastward
    assert np.allclose(aspect, 270.0, atol=1.0)


# ---------------------------------------------------------------------------
# Weather: mocked
# ---------------------------------------------------------------------------

def _mock_weather_json():
    return {
        "hourly": {
            "time": ["2026-12-15T10:00", "2026-12-15T11:00", "2026-12-15T12:00"],
            "temperature_2m": [25.0, 26.0, 27.0],
            "relative_humidity_2m": [40.0, 38.0, 35.0],
            "wind_speed_10m": [5.0, 6.0, 7.0],
            "wind_direction_10m": [270.0, 270.0, 270.0],
            "precipitation": [0.0, 0.0, 0.0],
        }
    }


def test_build_weather_fields_mocked():
    with patch("src.features.weather.requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json = _mock_weather_json
        mock_get.return_value = mock_resp

        (temp, rh, wind, wdir, precip, sources) = build_weather_fields(
            lat=44.84, lon=-0.58, start_time_utc="2026-12-15T10:30:00+00:00",
            shape=(4, 4),
        )

        assert temp == pytest.approx(25.0)
        assert rh == pytest.approx(40.0)
        assert wind == pytest.approx(5.0)
        assert wdir == pytest.approx(270.0)
        assert precip == pytest.approx(0.0)
        assert sources["weather"] == "open_meteo_era5"
        assert "weather_resolution_km" in sources


def test_build_weather_fields_request_failed_raises():
    with patch("src.features.weather.requests.get") as mock_get:
        import requests
        mock_get.side_effect = requests.RequestException("network down")
        with pytest.raises(RuntimeError, match="Open-Meteo request failed"):
            build_weather_fields(
                lat=44.84, lon=-0.58,
                start_time_utc="2026-12-15T10:30:00+00:00",
                shape=(4, 4),
            )


# ---------------------------------------------------------------------------
# load_local_inputs: mocked dependencies
# ---------------------------------------------------------------------------

def _make_inputs_mocks():
    g = make_local_grid(-0.58, 44.84, half_size_km=2, cell_size_m=250)
    return g


@patch("src.data.local_inputs.build_weather_fields")
@patch("src.data.local_inputs.load_fuel_proxy")
@patch("src.data.local_inputs.load_terrain")
def test_load_local_inputs_assembles_all(
    mock_terrain, mock_fuel, mock_weather,
):
    g = _make_inputs_mocks()

    mock_weather.return_value = (
        30.0, 25.0, 5.0, 270.0, 0.0,
        {"weather": "open_meteo_era5", "weather_resolution_km": "9"},
    )

    fuel_arr = np.ones(g.shape, dtype=int)
    fuel_arr[0, 0] = NON_FUEL
    mock_fuel.return_value = MagicMock(
        fuel=fuel_arr,
        source_id="esa_worldcover",
        native_resolution_m=10,
        note="land cover proxy",
    )

    mock_terrain.return_value = MagicMock(
        slope_deg=np.full(g.shape, 10.0),
        aspect_deg=np.full(g.shape, 90.0),
        source_id="copernicus_dem",
        note="30m DEM",
    )

    inputs = load_local_inputs(g, "2026-07-15T12:00:00+00:00")

    inputs.validate()
    assert inputs.temperature_c == 30.0
    assert inputs.relative_humidity_pct == 25.0
    assert inputs.wind_speed_ms == 5.0
    assert inputs.wind_dir_deg == 270.0
    assert inputs.sources["weather"] == "open_meteo_era5"
    assert inputs.sources["fuel"] == "esa_worldcover"
    assert inputs.sources["terrain"] == "copernicus_dem"
    assert inputs.fuel[0, 0] == NON_FUEL


@patch("src.data.local_inputs.build_weather_fields")
@patch("src.data.local_inputs.load_fuel_proxy")
def test_load_local_inputs_fuel_failure_raises(mock_fuel, mock_weather):
    g = _make_inputs_mocks()

    mock_weather.return_value = (
        30.0, 25.0, 5.0, 270.0, 0.0,
        {"weather": "open_meteo_era5"},
    )
    mock_fuel.side_effect = RuntimeError("tile not found")

    with pytest.raises(RuntimeError, match="Fuel proxy unavailable"):
        load_local_inputs(g, "2026-07-15T12:00:00+00:00")


@patch("src.data.local_inputs.build_weather_fields")
@patch("src.data.local_inputs.load_fuel_proxy")
@patch("src.data.local_inputs.load_terrain")
def test_load_local_inputs_terrain_falls_back_to_flat(
    mock_terrain, mock_fuel, mock_weather,
):
    g = _make_inputs_mocks()

    mock_weather.return_value = (
        30.0, 25.0, 5.0, 270.0, 0.0,
        {"weather": "open_meteo_era5"},
    )
    fuel_arr = np.ones(g.shape, dtype=int)
    mock_fuel.return_value = MagicMock(
        fuel=fuel_arr, source_id="esa_worldcover",
        native_resolution_m=10, note="x",
    )
    # Simulate CDS unavailable: load_terrain returns flat terrain
    from src.features.terrain import TerrainFields
    mock_terrain.return_value = TerrainFields(
        slope_deg=np.zeros(g.shape, dtype=float),
        aspect_deg=-np.ones(g.shape, dtype=float),
        source_id="none",
        native_resolution_m=None,
        note="No DEM loaded — flat terrain placeholder.",
    )

    inputs = load_local_inputs(g, "2026-07-15T12:00:00+00:00")
    inputs.validate()
    # Flat fallback: slope = 0, aspect = -1
    assert (inputs.slope_deg == 0.0).all()
    assert (inputs.aspect_deg == -1.0).all()
    assert inputs.sources["terrain"] == "none"


def test_grid_center_wgs84_roundtrip():
    g = make_local_grid(-0.58, 44.84, half_size_km=2, cell_size_m=250)
    lon, lat = _grid_center_wgs84(g)
    # Should be close to the centre point
    assert lon == pytest.approx(-0.58, abs=0.05)
    assert lat == pytest.approx(44.84, abs=0.05)
