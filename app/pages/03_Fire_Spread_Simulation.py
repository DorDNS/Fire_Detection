"""Page 03 — Fire Spread Simulation (OWNER: B).

Streamlit page for Model 2: simulates wildfire spread over +1 h, +3 h and +6 h
horizons from an observed ignition point, using synthetic inputs (Phase 1) or
real inputs via load_local_inputs() (Phase 3).

Displays:
  - simulated contour distinct from the observed ignition point
  - affected surface (ha) per horizon
  - dominant spread direction per horizon
  - source, resolution, date and limitations (never invented metrics)
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import streamlit as st

from src.models.spread import demo_inputs, simulate
from src.contracts import HORIZONS_HOURS, NON_FUEL, CELL_STATE_NAMES


def _ignition_cell(inputs) -> tuple[int, int]:
    """Pick a combustible cell for ignition (avoid NON_FUEL)."""
    n_rows, n_cols = inputs.grid.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if inputs.fuel[r, c] != NON_FUEL:
                return (r, c)
    # Fallback: centre cell
    return (n_rows // 2, n_cols // 2)


def _direction_label(deg: float | None) -> str:
    if deg is None:
        return "—"
    cardinals = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((deg + 22.5) // 45) % 8
    return cardinals[idx]


def main() -> None:
    st.set_page_config(page_title="Fire Spread Simulation", page_icon="🔥", layout="wide")
    st.title("Fire Spread Simulation — Model 2")
    st.caption("Physics-informed cellular automaton — horizons +1 h, +3 h, +6 h")

    st.sidebar.header("Simulation parameters")

    # --- Inputs: synthetic (Phase 1) ---
    st.sidebar.subheader("Inputs (synthetic demo)")
    wind_speed = st.sidebar.slider("Wind speed (m/s)", 0.0, 30.0, 5.0, 0.5)
    wind_dir = st.sidebar.slider(
        "Wind direction FROM (°, meteorological)", 0, 359, 270, 1,
        help="270 = from the west, pushes fire toward the east",
    )
    humidity = st.sidebar.slider("Relative humidity (%)", 0, 100, 25, 1)
    temperature = st.sidebar.slider("Temperature (°C)", -10.0, 50.0, 30.0, 0.5)
    cell_size = st.sidebar.slider("Cell resolution (m)", 50, 1000, 250, 50)

    # --- Build synthetic inputs ---
    from src.models.spread.synthetic import SyntheticConfig, generate_inputs

    cfg = SyntheticConfig(
        seed=42,
        territory_id="FR",
        lon=-0.58,
        lat=44.84,
        half_size_km=10.0,
        cell_size_m=float(cell_size),
        wind_speed_ms=wind_speed,
        wind_dir_from_deg=float(wind_dir),
        temperature_c=temperature,
        relative_humidity_pct=float(humidity),
    )
    inputs = generate_inputs(cfg)

    st.subheader("Study zone")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Territory", inputs.grid.territory_id)
        st.metric("CRS", inputs.grid.crs)
    with col2:
        st.metric("Grid", f"{inputs.grid.n_rows} x {inputs.grid.n_cols}")
        st.metric("Cell size", f"{inputs.grid.cell_size_m} m")
    with col3:
        st.metric("Cell area", f"{inputs.grid.cell_area_ha:.2f} ha")
        fuel_cells = int((inputs.fuel != NON_FUEL).sum())
        st.metric("Combustible cells", f"{fuel_cells}")

    # --- Run simulation ---
    st.sidebar.subheader("Ignition")
    st.sidebar.caption("Ignition point is user-selected; never deduced from an image "
                       "without reliable GPS (geolocation_status = unknown).")

    if st.sidebar.button("Run simulation", type="primary"):
        ignition = _ignition_cell(inputs)
        result = simulate(
            inputs=inputs,
            ignition_rowcol=ignition,
            horizons_hours=list(HORIZONS_HOURS),
            seed=42,
            start_time_utc=datetime.now(timezone.utc).isoformat(),
        )

        st.success(f"Simulation {result.simulation_id[:8]} — "
                   f"ignition at cell {result.ignition_rowcol}")

        # --- Results per horizon ---
        for h in HORIZONS_HOURS:
            with st.expander(f"+{h} h — affected area: {result.area_ha[h]:.2f} ha",
                             expanded=(h == 1)):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Affected area", f"{result.area_ha[h]:.2f} ha")
                    st.metric("Affected cells", int(result.affected[h].sum()))
                with c2:
                    d = result.dominant_direction_deg[h]
                    st.metric("Dominant direction",
                              f"{_direction_label(d)}"
                              + (f" ({d:.0f}°)" if d is not None else ""))
                with c3:
                    st.metric("Horizon", f"+{h} h")

                # Show a simple ASCII/text representation of the affected zone
                mask = result.affected[h]
                if mask.any():
                    rows, cols = np.where(mask)
                    r_min, r_max = rows.min(), rows.max()
                    c_min, c_max = cols.min(), cols.max()
                    sub = mask[r_min:r_max + 1, c_min:c_max + 1]
                    st.text("Simulated affected zone (# = burning/burned, . = safe):")
                    for row in sub:
                        st.text("".join("#" if v else "." for v in row))

        # --- Provenance & limitations ---
        st.subheader("Source & limitations")
        st.write(f"**Start time (UTC):** {result.start_time_utc}")
        st.write(f"**Method:** {result.method}")
        st.write(f"**Grid resolution:** {result.grid_resolution_m} m")
        st.write(f"**Sources:** {result.sources}")
        st.write("**Limitations:**")
        for lim in result.limitations:
            st.write(f"- {lim}")
        st.info("This is a simplified, physics-informed spread model — not calibrated, "
                "not a Navier–Stokes / CFD solve, not an operational forecast.")
    else:
        st.info("Adjust parameters in the sidebar and click **Run simulation**.")


if __name__ == "__main__":
    main()
