"""Page 03 — Fire Spread Simulation (OWNER: B).

Streamlit page for Model 2 with an interactive map of France.
Click on the map to set the fire ignition point, select a season for
weather parameters, and visualise the simulated spread over +1 / +3 / +6 h
horizons using real data (weather, fuel, terrain) where available.
"""
from __future__ import annotations

from datetime import datetime, timezone

import folium
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

from src.contracts import HORIZONS_HOURS, NON_FUEL
from src.models.spread import simulate, generate_inputs, SyntheticConfig
from src.data.local_inputs import load_local_inputs
from src.utils.geo import make_local_grid, to_wgs84

# ── Season → default weather parameters ──────────────────────────────────
SEASON_PRESETS = {
    "Summer": {
        "temperature_c": 30.0,
        "relative_humidity_pct": 30.0,
        "wind_speed_ms": 8.0,
        "wind_dir_deg": 270.0,
        "precip_mm_24h": 0.0,
    },
    "Autumn": {
        "temperature_c": 15.0,
        "relative_humidity_pct": 60.0,
        "wind_speed_ms": 7.0,
        "wind_dir_deg": 225.0,
        "precip_mm_24h": 1.0,
    },
    "Winter": {
        "temperature_c": 5.0,
        "relative_humidity_pct": 80.0,
        "wind_speed_ms": 5.0,
        "wind_dir_deg": 225.0,
        "precip_mm_24h": 2.0,
    },
    "Spring": {
        "temperature_c": 15.0,
        "relative_humidity_pct": 55.0,
        "wind_speed_ms": 6.0,
        "wind_dir_deg": 225.0,
        "precip_mm_24h": 1.0,
    },
}

HORIZON_COLORS = {1: "#FF0000", 3: "#FF8C00", 6: "#FFD700"}  # red, orange, yellow


def _cell_to_lonlat(grid, row: int, col: int) -> tuple[float, float]:
    """Convert a grid cell centre to (lon, lat) in WGS84."""
    x, y = grid.cell_center(row, col)
    return to_wgs84(x, y, grid.territory_id)


def _find_ignition_cell(inputs) -> tuple[int, int] | None:
    """Find the first combustible cell (not NON_FUEL)."""
    n_rows, n_cols = inputs.grid.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if inputs.fuel[r, c] != NON_FUEL:
                return (r, c)
    return None


def _add_zone_to_map(m: folium.Map, grid, mask: np.ndarray, color: str, horizon: int) -> int:
    """Add affected cells of one horizon as circle markers. Returns count added."""
    count = 0
    rows, cols = np.where(mask)
    for r, c in zip(rows.tolist(), cols.tolist()):
        try:
            lon, lat = _cell_to_lonlat(grid, r, c)
            folium.CircleMarker(
                location=[lat, lon],
                radius=4,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.6,
                popup=f"+{horizon} h",
            ).add_to(m)
            count += 1
        except Exception:
            continue
    return count


def main() -> None:
    st.set_page_config(page_title="Fire Spread Simulation", page_icon="🔥", layout="wide")
    st.title("🔥 Fire Spread Simulation — Model 2")
    st.caption("Select a season, click on the map of France to set the ignition point, "
               "and visualise the simulated spread over +1 / +3 / +6 h horizons.")

    # ── Sidebar controls ───────────────────────────────────────────────
    st.sidebar.header("Simulation parameters")

    season = st.sidebar.selectbox("Season", list(SEASON_PRESETS.keys()), index=0)
    sp = SEASON_PRESETS[season]

    st.sidebar.subheader("Weather (adjusted from season)")
    c1, c2 = st.sidebar.columns(2)
    with c1:
        temperature_c = st.number_input("Temperature (°C)", value=float(sp["temperature_c"]), step=0.5)
        relative_humidity_pct = st.number_input("Relative humidity (%)", value=float(sp["relative_humidity_pct"]), step=1.0)
    with c2:
        wind_speed_ms = st.number_input("Wind speed (m/s)", value=float(sp["wind_speed_ms"]), step=0.5)
        wind_dir_deg = st.number_input("Wind direction FROM (°)", value=float(sp["wind_dir_deg"]), step=1.0, min_value=0.0, max_value=359.0)
    precip_mm_24h = st.sidebar.number_input("Precipitation 24 h (mm)", value=float(sp["precip_mm_24h"]), step=0.1)

    cell_size_m = st.sidebar.slider("Cell resolution (m)", 50, 1000, 250, 50)
    half_size_km = st.sidebar.slider("Area of interest half-size (km)", 2, 20, 10, 1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Map** — click anywhere to set the ignition point.")

    # ── Session state for ignition point ───────────────────────────────
    if "ignition_lonlat" not in st.session_state:
        st.session_state.ignition_lonlat = (2.5, 46.6)  # centre of France

    # ── Interactive map ────────────────────────────────────────────────
    st.subheader("Select ignition point on the map")
    m = folium.Map(location=[46.6, 2.5], zoom_start=6, tiles="OpenStreetMap")

    # Current ignition marker
    folium.Marker(
        location=[st.session_state.ignition_lonlat[1], st.session_state.ignition_lonlat[0]],
        popup="Ignition point (click map to move)",
        icon=folium.Icon(color="darkred", icon="info-sign"),
    ).add_to(m)

    map_data = st_folium(m, width=700, height=500, returned_objects=["last_clicked"], key="ignition_map")

    if map_data and map_data.get("last_clicked"):
        clicked = map_data["last_clicked"]
        st.session_state.ignition_lonlat = (float(clicked["lng"]), float(clicked["lat"]))
        st.rerun()

    lon, lat = st.session_state.ignition_lonlat
    st.info(f"**Ignition point:** {lat:.4f}°N, {lon:.4f}°E")

    # ── Run simulation ─────────────────────────────────────────────────
    if st.sidebar.button("Run simulation", type="primary"):
        # Build local grid around the clicked point
        grid = make_local_grid(lon, lat, half_size_km=half_size_km, cell_size_m=float(cell_size_m))

        # Try real data; fall back to synthetic if unavailable
        inputs = None
        data_note = ""
        try:
            start_time_utc = datetime.now(timezone.utc).isoformat()
            inputs = load_local_inputs(grid, start_time_utc)
            # Override weather with user-selected season values
            inputs.temperature_c = temperature_c
            inputs.relative_humidity_pct = relative_humidity_pct
            inputs.wind_speed_ms = wind_speed_ms
            inputs.wind_dir_deg = wind_dir_deg
            inputs.precip_mm_24h = precip_mm_24h
            data_note = "✅ Real data: Open-Meteo weather + ESA WorldCover fuel + OpenTopoData terrain"
            st.success(data_note)
        except Exception as exc:
            st.warning(f"⚠️ Real data unavailable ({exc}), using synthetic demo data.")
            cfg = SyntheticConfig(
                seed=42,
                territory_id=grid.territory_id,
                lon=lon,
                lat=lat,
                half_size_km=half_size_km,
                cell_size_m=float(cell_size_m),
                wind_speed_ms=wind_speed_ms,
                wind_dir_from_deg=wind_dir_deg,
                temperature_c=temperature_c,
                relative_humidity_pct=relative_humidity_pct,
                precip_mm_24h=precip_mm_24h,
            )
            inputs = generate_inputs(cfg)
            data_note = "⚠️ Synthetic demo data (no real data sources available)"

        # Find a combustible ignition cell
        ignition = _find_ignition_cell(inputs)
        if ignition is None:
            st.error("No combustible cell found in the selected area.")
            return

        # Convert ignition cell to lat/lon for display
        ix, iy = grid.cell_center(ignition[0], ignition[1])
        ign_lon, ign_lat = to_wgs84(ix, iy, grid.territory_id)

        # Run the simulation
        result = simulate(inputs, ignition, seed=42)

        # ── Metrics ────────────────────────────────────────────────────
        st.subheader("Simulation results")
        cols = st.columns(3)
        for i, h in enumerate([1, 3, 6]):
            with cols[i]:
                st.metric(f"+{h} h area", f"{result.area_ha[h]:.2f} ha")
                st.metric(f"+{h} h cells", int(result.affected[h].sum()))

        # ── Map with spread zones ──────────────────────────────────────
        st.subheader("Simulated spread zones on the map")
        m2 = folium.Map(location=[ign_lat, ign_lon], zoom_start=11, tiles="OpenStreetMap")

        # Ignition marker
        folium.Marker(
            location=[ign_lat, ign_lon],
            popup=f"Ignition ({ign_lat:.4f}, {ign_lon:.4f})",
            icon=folium.Icon(color="darkred", icon="info-sign"),
        ).add_to(m2)

        # Add zones per horizon
        for h in [1, 3, 6]:
            if result.affected[h].any():
                n_added = _add_zone_to_map(m2, grid, result.affected[h], HORIZON_COLORS[h], h)
                st.caption(f"+{h} h: {n_added} cells coloured on map")

        st_folium(m2, width=700, height=500, key="result_map")

        # ── Source & limitations ───────────────────────────────────────
        st.subheader("Source & limitations")
        st.write(f"**Start time (UTC):** {result.start_time_utc}")
        st.write(f"**Grid resolution:** {result.grid_resolution_m} m")
        st.write(f"**Ignition cell:** {ignition} (lat {ign_lat:.4f}, lon {ign_lon:.4f})")
        st.write(f"**Sources:** {result.sources}")
        st.write(data_note)
        st.write("**Limitations:**")
        for lim in result.limitations:
            st.write(f"- {lim}")


if __name__ == "__main__":
    main()
