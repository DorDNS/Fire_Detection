"""Page 03 — Fire Spread Simulation (OWNER: B).

Interactive Streamlit page for Model 2:
- Click on the map of France to set the fire ignition point
- Weather, fuel and terrain parameters are fetched for the selected location
- Run the simulation and watch the fire spread through time (+1 / +3 / +6 h)
- Play / pause / stop animation controls with adjustable speed
- Results stay on the map until you change the ignition point
"""
from __future__ import annotations

from datetime import datetime, timezone
import time as _time

import folium
import numpy as np
import requests
import streamlit as st
from streamlit_folium import st_folium

from src.contracts import HORIZONS_HOURS, NON_FUEL
from src.models.spread import simulate, generate_inputs, SyntheticConfig
from src.data.local_inputs import load_local_inputs
from src.utils.geo import make_local_grid, to_wgs84

# ── Season → default weather parameters ──────────────────────────────────
SEASON_PRESETS = {
    "Summer": {"temperature_c": 30.0, "relative_humidity_pct": 30.0,
               "wind_speed_ms": 8.0, "wind_dir_deg": 270.0, "precip_mm_24h": 0.0},
    "Autumn": {"temperature_c": 15.0, "relative_humidity_pct": 60.0,
               "wind_speed_ms": 7.0, "wind_dir_deg": 225.0, "precip_mm_24h": 1.0},
    "Winter": {"temperature_c": 5.0, "relative_humidity_pct": 80.0,
               "wind_speed_ms": 5.0, "wind_dir_deg": 225.0, "precip_mm_24h": 2.0},
    "Spring": {"temperature_c": 15.0, "relative_humidity_pct": 55.0,
               "wind_speed_ms": 6.0, "wind_dir_deg": 225.0, "precip_mm_24h": 1.0},
}

HORIZON_COLORS = {1: "#FF0000", 3: "#FF8C00", 6: "#FFD700"}  # red, orange, yellow


# ════════════════════════════════════════════════════════════════════════════
#  DATA FETCHERS (real APIs)
# ════════════════════════════════════════════════════════════════════════════

def fetch_weather(lat: float, lon: float) -> dict:
    """Fetch current weather from Open-Meteo for a location."""
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
                "timezone": "UTC",
            },
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()["current"]
        return {
            "source": "open_meteo_era5",
            "temperature_c": data.get("temperature_2m", 0.0),
            "relative_humidity_pct": data.get("relative_humidity_2m", 0.0),
            "wind_speed_ms": data.get("wind_speed_10m", 0.0),
            "wind_dir_deg": data.get("wind_direction_10m", 0.0),
            "precip_mm_24h": data.get("precipitation", 0.0),
        }
    except Exception as exc:
        return {"source": "open_meteo_era5", "error": str(exc)}


def fetch_terrain(lat: float, lon: float) -> dict:
    """Fetch elevation from OpenTopoData SRTM30m for a location."""
    try:
        r = requests.get(
            "https://api.opentopodata.org/v1/srtm30m",
            params={"locations": f"{lat},{lon}"},
            timeout=15,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
        elevation = results[0].get("elevation") if results else None
        return {
            "source": "opentopodata_srtm30m",
            "elevation_m": elevation,
            "resolution_m": 30,
        }
    except Exception as exc:
        return {"source": "opentopodata_srtm30m", "error": str(exc)}


def fetch_fuel(lat: float, lon: float) -> dict:
    """Fetch fuel class from ESA WorldCover for a location."""
    try:
        lat_band = int(abs(lat) // 3) * 3
        lat_dir = "N" if lat >= 0 else "S"
        lon_band = int(-(-abs(lon) // 3)) * 3
        lon_dir = "E" if lon >= 0 else "W"
        tile = f"{lat_dir}{lat_band:02d}{lon_dir}{lon_band:03d}"
        url = (
            f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
            f"v100/2020/map/ESA_WorldCover_10m_2020_v100_{tile}_Map.tif"
        )
        import rasterio
        with rasterio.open(f"/vsicurl/{url}") as src:
            import rasterio.warp
            from rasterio.transform import rowcol
            x, y = src.index(lon, lat)
            val = src.read(1)[x, y]
        non_fuel = {50, 60, 70, 80}  # built-up, bare, snow, water
        return {
            "source": "esa_worldcover",
            "fuel_class": int(val),
            "combustible": int(val) not in non_fuel and val != 0,
            "resolution_m": 10,
        }
    except Exception as exc:
        return {"source": "esa_worldcover", "error": str(exc)}


# ════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ════════════════════════════════════════════════════════════════════════════

def _init_state() -> None:
    defaults = {
        "ignition_lonlat": (2.5, 46.6),
        "dataset_params": None,
        "simulation_result": None,
        "ignition_cell": None,
        "grid": None,
        "play": False,
        "time_step": 0.0,        # hours, 0 → 6
        "animation_speed": 1.0,  # x speed
        "last_map_click": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _cell_to_lonlat(grid, row: int, col: int) -> tuple[float, float]:
    x, y = grid.cell_center(row, col)
    return to_wgs84(x, y, grid.territory_id)


def _find_ignition_cell(inputs) -> tuple[int, int] | None:
    n_rows, n_cols = inputs.grid.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if inputs.fuel[r, c] != NON_FUEL:
                return (r, c)
    return None


def _build_map(grid, ignition_rowcol, result=None, time_step_h: float = 0.0):
    """Build a folium map with ignition marker and spread zones."""
    ix, iy = grid.cell_center(ignition_rowcol[0], ignition_rowcol[1])
    ign_lon, ign_lat = to_wgs84(ix, iy, grid.territory_id)

    m = folium.Map(location=[ign_lat, ign_lon], zoom_start=11, tiles="OpenStreetMap")

    # Ignition marker
    folium.Marker(
        location=[ign_lat, ign_lon],
        popup=f"Ignition ({ign_lat:.4f}°N, {ign_lon:.4f}°E)",
        icon=folium.Icon(color="darkred", icon="info-sign"),
    ).add_to(m)

    if result is None:
        st_folium(m, width=700, height=500, key="base_map")
        return

    # Determine which cells are burning at the current time step
    # Interpolate between horizons
    horizons = sorted(HORIZONS_HOURS)
    active_mask = np.zeros_like(result.affected[1], dtype=bool)

    if time_step_h <= 0:
        active_mask = np.zeros_like(result.affected[1], dtype=bool)
    elif time_step_h >= 6:
        active_mask = result.affected[6]
    else:
        # Find surrounding horizons
        h_lo = max(h for h in horizons if h <= time_step_h)
        h_hi = min(h for h in horizons if h >= time_step_h)
        if h_lo == h_hi:
            active_mask = result.affected[h_lo]
        else:
            frac = (time_step_h - h_lo) / (h_hi - h_lo)
            mask_lo = result.affected[h_lo]
            mask_hi = result.affected[h_hi]
            # Show cells that are burning at h_lo plus fraction of new cells
            newly_burning = mask_hi & ~mask_lo
            active_mask = mask_lo | (newly_burning & (np.random.random(mask_lo.shape) < frac))

    # Add zones per horizon (persistent layers)
    for h in [1, 3, 6]:
        if result.affected[h].any():
            color = HORIZON_COLORS[h]
            rows, cols = np.where(result.affected[h])
            for r, c in zip(rows.tolist(), cols.tolist()):
                try:
                    rlon, rlat = _cell_to_lonlat(grid, r, c)
                    folium.CircleMarker(
                        location=[rlat, rlon],
                        radius=3,
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.5,
                        popup=f"+{h} h",
                    ).add_to(m)
                except Exception:
                    continue

    # Highlight current time-step fire front
    if active_mask.any():
        rows, cols = np.where(active_mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            try:
                rlon, rlat = _cell_to_lonlat(grid, r, c)
                folium.CircleMarker(
                    location=[rlat, rlon],
                    radius=5,
                    color="#000000",
                    fill=True,
                    fill_color="#00FF00",
                    fill_opacity=0.8,
                    popup=f"t={time_step_h:.1f} h",
                ).add_to(m)
            except Exception:
                continue

    st_folium(m, width=700, height=500, key="simulation_map")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN UI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    st.set_page_config(page_title="Fire Spread Simulation", page_icon="🔥", layout="wide")
    st.title("🔥 Fire Spread Simulation — Model 2")
    st.caption(
        "Click on the map of France to set the ignition point. Weather, fuel and terrain "
        "are fetched for the selected location. Run the simulation and watch the fire "
        "spread through time with play / pause / speed controls."
    )

    # ── Sidebar: dataset parameters ──────────────────────────────────
    st.sidebar.header("📊 Dataset parameters (at ignition point)")

    dp = st.session_state.dataset_params
    if dp is None:
        st.sidebar.info("Click on the map to load dataset parameters.")
    else:
        w = dp.get("weather", {})
        t = dp.get("terrain", {})
        f = dp.get("fuel", {})
        st.sidebar.write("**Weather (Open-Meteo):**")
        st.sidebar.write(f"• Temperature: {w.get('temperature_c', 'N/A')}°C")
        st.sidebar.write(f"• Humidity: {w.get('relative_humidity_pct', 'N/A')}%")
        st.sidebar.write(f"• Wind: {w.get('wind_speed_ms', 'N/A')} m/s from {w.get('wind_dir_deg', 'N/A')}°")
        st.sidebar.write(f"• Precip: {w.get('precip_mm_24h', 'N/A')} mm")
        st.sidebar.write("**Terrain (OpenTopoData):**")
        st.sidebar.write(f"• Elevation: {t.get('elevation_m', 'N/A')} m")
        st.sidebar.write(f"• Resolution: {t.get('resolution_m', 'N/A')} m")
        st.sidebar.write("**Fuel (ESA WorldCover):**")
        st.sidebar.write(f"• Class: {f.get('fuel_class', 'N/A')}")
        st.sidebar.write(f"• Combustible: {'Yes' if f.get('combustible') else 'No'}")
        st.sidebar.write(f"• Resolution: {f.get('resolution_m', 'N/A')} m")

    st.sidebar.markdown("---")

    # ── Sidebar: animation controls ────────────────────────────────────
    st.sidebar.header("🎬 Animation controls")

    has_result = st.session_state.simulation_result is not None

    col_play, col_pause, col_stop = st.sidebar.columns(3)
    if col_play.button("▶ Play", disabled=not has_result, use_container_width=True):
        st.session_state.play = True
    if col_pause.button("⏸ Pause", disabled=not has_result, use_container_width=True):
        st.session_state.play = False
    if col_stop.button("⏹ Stop", disabled=not has_result, use_container_width=True):
        st.session_state.play = False
        st.session_state.time_step = 0.0

    speed = st.sidebar.slider("Speed (×)", 0.1, 5.0, st.session_state.animation_speed, 0.1,
                              key="speed_slider")
    st.session_state.animation_speed = speed

    time_step = st.sidebar.slider(
        "Time (h)", 0.0, 6.0, st.session_state.time_step, 0.1,
        key="time_slider",
    )
    st.session_state.time_step = time_step

    # ── Sidebar: season & manual weather override ─────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("Season preset")
    season = st.sidebar.selectbox("Season", list(SEASON_PRESETS.keys()), index=0,
                                  key="season_select")
    sp = SEASON_PRESETS[season]

    st.sidebar.subheader("Manual override")
    temperature_c = st.sidebar.number_input("Temperature (°C)", value=float(sp["temperature_c"]), step=0.5,
                                            key="temp_input")
    relative_humidity_pct = st.sidebar.number_input("Relative humidity (%)", value=float(sp["relative_humidity_pct"]), step=1.0,
                                                    key="hum_input")
    wind_speed_ms = st.sidebar.number_input("Wind speed (m/s)", value=float(sp["wind_speed_ms"]), step=0.5,
                                            key="wind_input")
    wind_dir_deg = st.sidebar.number_input("Wind direction FROM (°)", value=float(sp["wind_dir_deg"]), step=1.0,
                                           min_value=0.0, max_value=359.0, key="wdir_input")
    precip_mm_24h = st.sidebar.number_input("Precipitation 24 h (mm)", value=float(sp["precip_mm_24h"]), step=0.1,
                                            key="precip_input")

    cell_size_m = st.sidebar.slider("Cell resolution (m)", 50, 1000, 250, 50, key="cell_input")
    half_size_km = st.sidebar.slider("Area half-size (km)", 2, 20, 10, 1, key="area_input")

    # ── Interactive map ────────────────────────────────────────────────
    st.subheader("🗺️ Select ignition point on the map of France")
    lon, lat = st.session_state.ignition_lonlat

    m = folium.Map(location=[lat, lon], zoom_start=6, tiles="OpenStreetMap")
    folium.Marker(
        location=[lat, lon],
        popup=f"Ignition ({lat:.4f}°N, {lon:.4f}°E)",
        icon=folium.Icon(color="darkred", icon="info-sign"),
    ).add_to(m)

    map_data = st_folium(m, width=700, height=500, returned_objects=["last_clicked"], key="ignition_map")

    # Handle map click
    if map_data and map_data.get("last_clicked"):
        clicked = map_data["last_clicked"]
        new_lonlat = (float(clicked["lng"]), float(clicked["lat"]))
        if new_lonlat != st.session_state.ignition_lonlat:
            st.session_state.ignition_lonlat = new_lonlat
            st.session_state.simulation_result = None  # clear old results
            st.session_state.time_step = 0.0
            st.session_state.play = False
            st.rerun()

    lon, lat = st.session_state.ignition_lonlat
    st.info(f"**Ignition point:** {lat:.4f}°N, {lon:.4f}°E")

    # Fetch dataset parameters when location changes (only if not already fetched for this location)
    if dp is None or abs(dp.get("lat", 999) - lat) > 0.001 or abs(dp.get("lon", 999) - lon) > 0.001:
        with st.spinner("Fetching weather, fuel and terrain data..."):
            weather = fetch_weather(lat, lon)
            terrain = fetch_terrain(lat, lon)
            fuel = fetch_fuel(lat, lon)
            st.session_state.dataset_params = {
                "lat": lat, "lon": lon,
                "weather": weather, "terrain": terrain, "fuel": fuel,
            }
            st.session_state.simulation_result = None
            st.session_state.time_step = 0.0
            st.session_state.play = False

    # ── Run simulation ─────────────────────────────────────────────────
    run_btn = st.sidebar.button("▶ Run simulation", type="primary", use_container_width=True)

    if run_btn:
        grid = make_local_grid(lon, lat, half_size_km=half_size_km, cell_size_m=float(cell_size_m))

        dp = st.session_state.dataset_params
        w = dp.get("weather", {})
        t = dp.get("terrain", {})
        f = dp.get("fuel", {})

        inputs = None
        data_note = ""
        try:
            start_time_utc = datetime.now(timezone.utc).isoformat()
            inputs = load_local_inputs(grid, start_time_utc)
            # Override with user-selected / season values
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
                seed=42, territory_id=grid.territory_id, lon=lon, lat=lat,
                half_size_km=half_size_km, cell_size_m=float(cell_size_m),
                wind_speed_ms=wind_speed_ms, wind_dir_from_deg=wind_dir_deg,
                temperature_c=temperature_c, relative_humidity_pct=relative_humidity_pct,
                precip_mm_24h=precip_mm_24h,
            )
            inputs = generate_inputs(cfg)
            data_note = "⚠️ Synthetic demo data (real data sources unavailable)"

        ignition = _find_ignition_cell(inputs)
        if ignition is None:
            st.error("No combustible cell found in the selected area.")
            return

        result = simulate(inputs, ignition, seed=42)

        st.session_state.simulation_result = result
        st.session_state.ignition_cell = ignition
        st.session_state.grid = grid
        st.session_state.time_step = 0.0
        st.session_state.play = False
        st.rerun()

    # ── Display simulation results ─────────────────────────────────────
    result = st.session_state.simulation_result
    grid = st.session_state.grid
    ignition = st.session_state.ignition_cell

    if result is not None and grid is not None and ignition is not None:
        st.subheader("📈 Simulation results")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("+1 h area", f"{result.area_ha[1]:.2f} ha")
            st.metric("+1 h cells", int(result.affected[1].sum()))
        with c2:
            st.metric("+3 h area", f"{result.area_ha[3]:.2f} ha")
            st.metric("+3 h cells", int(result.affected[3].sum()))
        with c3:
            st.metric("+6 h area", f"{result.area_ha[6]:.2f} ha")
            st.metric("+6 h cells", int(result.affected[6].sum()))

        # Current time-step info
        st.metric("Current time", f"{st.session_state.time_step:.1f} h")

        # ── Map with spread zones ──────────────────────────────────────
        st.subheader("🗺️ Simulated spread on the map")
        _build_map(grid, ignition, result, st.session_state.time_step)

        # ── Source & limitations ───────────────────────────────────────
        with st.expander("Source & limitations", expanded=False):
            st.write(f"**Start time (UTC):** {result.start_time_utc}")
            st.write(f"**Grid resolution:** {result.grid_resolution_m} m")
            st.write(f"**Ignition cell:** {ignition}")
            st.write(f"**Sources:** {result.sources}")
            st.write("**Limitations:**")
            for lim in result.limitations:
                st.write(f"- {lim}")

    # ── Auto-advance time step when playing ────────────────────────────
    if st.session_state.play and result is not None:
        new_time = st.session_state.time_step + 0.1 * st.session_state.animation_speed
        if new_time > 6.0:
            new_time = 6.0
            st.session_state.play = False
        st.session_state.time_step = new_time
        # Small delay for animation effect, then rerun
        import time as _time
        _time.sleep(0.1)
        st.rerun()


if __name__ == "__main__":
    main()
