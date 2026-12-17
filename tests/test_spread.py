"""Tests for Model 2 — Fire Spread Estimation (OWNER: B).

Covers: synthetic inputs, physics factors, cellular automaton, simulate().
"""
from __future__ import annotations

import numpy as np
import pytest

from src.contracts import (
    BURNED,
    BURNING,
    HORIZONS_HOURS,
    LocalInputs,
    NON_FUEL,
    UNBURNED,
    SimulationResult,
)
from src.models.spread import demo_inputs, generate_inputs, SyntheticConfig, simulate
from src.models.spread.cellular_automaton import CellularAutomaton
from src.models.spread.physics import (
    fuel_factor,
    moisture_factor,
    slope_factor,
    wind_factor,
    ros_m_per_min,
)
from src.utils.geo import make_local_grid


# ---------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------

def test_synthetic_inputs_validate():
    inputs = demo_inputs()
    inputs.validate()


def test_synthetic_inputs_has_fuel_and_non_fuel():
    inputs = demo_inputs()
    assert (inputs.fuel == 1).any()
    assert (inputs.fuel == NON_FUEL).any()  # road stripe + corner


def test_synthetic_inputs_deterministic():
    a = generate_inputs(SyntheticConfig(seed=7))
    b = generate_inputs(SyntheticConfig(seed=7))
    np.testing.assert_array_equal(a.fuel, b.fuel)
    assert a.wind_speed_ms == b.wind_speed_ms


# ---------------------------------------------------------------------------
# Physics factors
# ---------------------------------------------------------------------------

def test_fuel_factor_non_fuel_is_small():
    # NON_FUEL (built-up/urban) can burn but slowly -> small but non-zero factor
    cfg_bounds = [0.0, 1.5]
    factor = fuel_factor(NON_FUEL)
    assert 0.0 < factor <= cfg_bounds[1]
    assert factor == pytest.approx(0.15)


def test_fuel_factor_combustible_is_one():
    assert fuel_factor(1) == pytest.approx(1.0)


def test_wind_factor_downwind_max():
    # Wind from west (270) pushes toward east (90). Spreading toward east = downwind.
    f = wind_factor(5.0, 270.0, 90.0)
    assert f >= 1.0


def test_wind_factor_upwind_min():
    # Wind from west pushes toward east. Spreading toward west = upwind.
    f = wind_factor(5.0, 270.0, 270.0)
    assert f <= 1.0


def test_wind_factor_bounded():
    f = wind_factor(50.0, 270.0, 90.0)  # extreme wind
    assert 0.5 <= f <= 6.0


def test_slope_factor_uphill_boost():
    # aspect=90 (downhill toward east). Spreading toward west (270) = uphill.
    f = slope_factor(20.0, 90.0, 270.0)
    assert f >= 1.0


def test_slope_factor_downhill_reduction():
    # aspect=90 (downhill toward east). Spreading toward east (90) = downhill.
    f = slope_factor(20.0, 90.0, 90.0)
    assert f <= 1.0


def test_slope_factor_bounded():
    f = slope_factor(80.0, 0.0, 180.0)
    assert 0.5 <= f <= 4.0


def test_moisture_factor_range():
    assert moisture_factor(0.0) == pytest.approx(1.0)
    assert moisture_factor(100.0) == pytest.approx(0.0)
    assert 0.0 <= moisture_factor(50.0) <= 1.0


def test_ros_m_per_min_positive():
    ros = ros_m_per_min(1, 5.0, 270.0, 90.0, 10.0, 90.0, 25.0)
    assert ros > 0.0


def test_ros_small_for_non_fuel():
    # NON_FUEL (built-up/urban) burns slowly -> ROS > 0 but small
    ros = ros_m_per_min(NON_FUEL, 5.0, 270.0, 90.0, 10.0, 90.0, 25.0)
    assert ros > 0.0
    assert ros < 1.0  # Much slower than combustible fuel


# ---------------------------------------------------------------------------
# Cellular automaton
# ---------------------------------------------------------------------------

def _small_inputs() -> LocalInputs:
    # Minimum allowed cell size (50 m) with strong wind so fire crosses a cell
    # in one 10-min step (ROS ~ 10 m/min -> 100 m per step > 50 m cell).
    g = make_local_grid(-0.58, 44.84, half_size_km=0.5, cell_size_m=50)
    fuel = np.ones(g.shape, int)
    fuel[0, 0] = NON_FUEL  # corner non-fuel
    return LocalInputs(
        grid=g,
        fuel=fuel,
        slope_deg=np.zeros(g.shape),
        aspect_deg=np.zeros(g.shape),
        wind_speed_ms=20.0,  # strong wind to ensure spread
        wind_dir_deg=270.0,  # from west -> pushes east
        temperature_c=30.0,
        relative_humidity_pct=10.0,  # low humidity to ensure spread
    )


def test_ca_west_wind_pushes_east():
    inputs = _small_inputs()
    ca = CellularAutomaton(
        fuel=inputs.fuel,
        slope_deg=inputs.slope_deg,
        aspect_deg=inputs.aspect_deg,
        wind_speed_ms=inputs.wind_speed_ms,
        wind_dir_deg=inputs.wind_dir_deg,
        relative_humidity_pct=inputs.relative_humidity_pct,
        cell_size_m=inputs.grid.cell_size_m,
        time_step_minutes=10.0,
        seed=42,
    )
    state = np.full(inputs.fuel.shape, UNBURNED, dtype=int)
    state[inputs.fuel == NON_FUEL] = NON_FUEL
    # Ignite a cell near the west edge
    r, c = inputs.grid.n_rows // 2, 1
    state[r, c] = BURNING
    next_state = ca.step(state)
    # The cell to the east (c+1) should now be burning (wind from west pushes east)
    assert next_state[r, c + 1] == BURNING, "west wind should push fire east"


def test_ca_non_fuel_burns_slowly():
    # NON_FUEL (built-up/urban) CAN burn but slowly
    inputs = _small_inputs()
    ca = CellularAutomaton(
        fuel=inputs.fuel,
        slope_deg=inputs.slope_deg,
        aspect_deg=inputs.aspect_deg,
        wind_speed_ms=inputs.wind_speed_ms,
        wind_dir_deg=inputs.wind_dir_deg,
        relative_humidity_pct=inputs.relative_humidity_pct,
        cell_size_m=inputs.grid.cell_size_m,
        time_step_minutes=10.0,
        seed=42,
    )
    state = np.full(inputs.fuel.shape, UNBURNED, dtype=int)
    state[inputs.fuel == NON_FUEL] = NON_FUEL
    # Ignite the non-fuel corner directly - it burns out
    state[0, 0] = BURNING
    next_state = ca.step(state)
    assert next_state[0, 0] == BURNED  # non-fuel cell burns out
    # Neighbouring combustible cells CAN catch from burning urban cell
    # (ROS uses neighbor's fuel factor, not burning cell's)
    assert next_state[0, 1] == BURNING  # combustible neighbour caught fire


def test_ca_high_humidity_slows_spread():
    base = _small_inputs()
    # Low humidity
    dry = LocalInputs(
        grid=base.grid, fuel=base.fuel, slope_deg=base.slope_deg,
        aspect_deg=base.aspect_deg, wind_speed_ms=base.wind_speed_ms,
        wind_dir_deg=base.wind_dir_deg, temperature_c=base.temperature_c,
        relative_humidity_pct=10.0,
    )
    # High humidity
    wet = LocalInputs(
        grid=base.grid, fuel=base.fuel, slope_deg=base.slope_deg,
        aspect_deg=base.aspect_deg, wind_speed_ms=base.wind_speed_ms,
        wind_dir_deg=base.wind_dir_deg, temperature_c=base.temperature_c,
        relative_humidity_pct=90.0,
    )

    def count_burning(inputs_obj):
        ca = CellularAutomaton(
            fuel=inputs_obj.fuel, slope_deg=inputs_obj.slope_deg,
            aspect_deg=inputs_obj.aspect_deg, wind_speed_ms=inputs_obj.wind_speed_ms,
            wind_dir_deg=inputs_obj.wind_dir_deg,
            relative_humidity_pct=inputs_obj.relative_humidity_pct,
            cell_size_m=inputs_obj.grid.cell_size_m,
            time_step_minutes=10.0, seed=42,
        )
        state = np.full(inputs_obj.fuel.shape, UNBURNED, dtype=int)
        state[inputs_obj.fuel == NON_FUEL] = NON_FUEL
        r, c = inputs_obj.grid.n_rows // 2, 1
        state[r, c] = BURNING
        for _ in range(5):
            state = ca.step(state)
        return int((state == BURNING).sum() + (state == BURNED).sum())

    assert count_burning(wet) <= count_burning(dry), "high humidity should slow spread"


# ---------------------------------------------------------------------------
# simulate()
# ---------------------------------------------------------------------------

def _combustible_ignition(inputs: LocalInputs) -> tuple[int, int]:
    """Find a cell that is combustible (not NON_FUEL) for ignition."""
    n_rows, n_cols = inputs.grid.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if inputs.fuel[r, c] != NON_FUEL:
                return (r, c)
    raise ValueError("no combustible cell found")


def test_simulate_reproducible():
    inputs = demo_inputs()
    ign = _combustible_ignition(inputs)
    r1 = simulate(inputs, ign, seed=42)
    r2 = simulate(inputs, ign, seed=42)
    for h in HORIZONS_HOURS:
        np.testing.assert_array_equal(r1.affected[h], r2.affected[h])
    assert r1.area_ha == r2.area_ha


def test_simulate_nested_horizons():
    inputs = demo_inputs()
    ign = _combustible_ignition(inputs)
    result = simulate(inputs, ign, seed=42)
    result.validate()  # checks nesting +1h ⊆ +3h ⊆ +6h


def test_simulate_all_horizons_present():
    inputs = demo_inputs()
    ign = _combustible_ignition(inputs)
    result = simulate(inputs, ign, seed=42)
    assert set(result.affected.keys()) == set(HORIZONS_HOURS)
    assert set(result.area_ha.keys()) == set(HORIZONS_HOURS)
    assert set(result.dominant_direction_deg.keys()) == set(HORIZONS_HOURS)


def test_simulate_area_grows_with_horizon():
    inputs = demo_inputs()
    ign = _combustible_ignition(inputs)
    result = simulate(inputs, ign, seed=42)
    assert result.area_ha[1] <= result.area_ha[3] <= result.area_ha[6]


def test_simulate_ignition_non_fuel_raises():
    inputs = demo_inputs()
    # Find a non-fuel cell
    non_fuel_cells = np.where(inputs.fuel == NON_FUEL)
    with pytest.raises(ValueError):
        simulate(inputs, (int(non_fuel_cells[0][0]), int(non_fuel_cells[1][0])), seed=42)


def test_simulate_outside_grid_raises():
    inputs = demo_inputs()
    with pytest.raises(ValueError):
        simulate(inputs, (999, 999), seed=42)


def test_simulate_public_signature_stable():
    import inspect
    sig = inspect.signature(simulate)
    assert list(sig.parameters)[:3] == ["inputs", "ignition_rowcol", "horizons_hours"]
