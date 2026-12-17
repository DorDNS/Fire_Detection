"""Page 03 — Fire Spread Simulation (OWNER: B).

Interactive Streamlit page for Model 2:
- Click on the map of France to set the fire ignition point
- Weather, fuel and terrain parameters are fetched for the selected location
- Run the simulation and see the simulated spread zones (+1 / +3 / +6 h)
- Results stay on the map until you click Reset
"""
from __future__ import annotations

from datetime import datetime, date, timezone
import hashlib

import folium
import numpy as np
import requests
import streamlit as st
from streamlit_folium import st_folium

from src.contracts import HORIZONS_HOURS, NON_FUEL
from src.models.spread import simulate, generate_inputs, SyntheticConfig
from src.data.local_inputs import load_local_inputs
from src.utils.geo import (
    LocalGrid,
    find_territory,
    get_territory,
    to_projected,
    to_wgs84,
)

# Zone colors by time horizon
ZONE_COLORS = {
    "0_1h": "#FFD700",   # yellow
    "1_3h": "#FF8C00",   # orange
    "3_6h": "#FF0000",   # red
}


# ════════════════════════════════════════════════════════════════════════════
#  DATA FETCHERS (real APIs)
# ════════════════════════════════════════════════════════════════════════════

def fetch_weather(lat: float, lon: float, sel_date: date | None) -> dict:
    """Fetch weather from Open-Meteo."""
    try:
        if sel_date is not None:
            date_str = sel_date.isoformat()
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "start_date": date_str, "end_date": date_str,
                    "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
                    "timezone": "UTC",
                },
                timeout=15,
            )
            r.raise_for_status()
            hourly = r.json()["hourly"]
            times = hourly.get("time", [])
            if not times:
                return {"source": "open_meteo_era5", "error": "No data for this date"}
            idx = len(times) // 2
            return {
                "source": "open_meteo_era5",
                "date": date_str,
                "temperature_c": hourly.get("temperature_2m", [0.0])[idx],
                "relative_humidity_pct": hourly.get("relative_humidity_2m", [0.0])[idx],
                "wind_speed_ms": hourly.get("wind_speed_10m", [0.0])[idx],
                "wind_dir_deg": hourly.get("wind_direction_10m", [0.0])[idx],
                "precip_mm_24h": hourly.get("precipitation", [0.0])[idx],
                "historical": True,
            }
        else:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "current_weather": True,
                    "timezone": "UTC",
                },
                timeout=15,
            )
            r.raise_for_status()
            cur = r.json()["current_weather"]
            return {
                "source": "open_meteo_era5",
                "date": "most recent",
                "temperature_c": cur.get("temperature", 0.0),
                "relative_humidity_pct": cur.get("relativehumidity", 0.0),
                "wind_speed_ms": cur.get("windspeed", 0.0),
                "wind_dir_deg": cur.get("winddirection", 0.0),
                "precip_mm_24h": cur.get("precipitation", 0.0),
                "historical": False,
            }
    except Exception as exc:
        return {"source": "open_meteo_era5", "error": str(exc)}


def fetch_terrain(lat: float, lon: float) -> dict:
    """Fetch elevation from OpenTopoData SRTM30m."""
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
    """Fetch fuel class from ESA WorldCover."""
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
            x, y = src.index(lon, lat)
            val = src.read(1)[x, y]
        non_fuel = {50, 60, 70, 80}
        return {
            "source": "esa_worldcover",
            "fuel_class": int(val),
            "combustible": int(val) not in non_fuel and val != 0,
            "resolution_m": 10,
        }
    except Exception as exc:
        return {"source": "esa_worldcover", "error": str(exc)}


# ════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ════════════════════════════════════════════════════════════════════════════

def _init_state() -> None:
    defaults = {
        "ignition_lonlat": None,
        "dataset_params": None,
        "simulation_result": None,
        "ignition_cell": None,
        "grid": None,
        "selected_date": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════════════

def make_custom_grid(lon: float, lat: float, half_size_km: float, cell_size_m: float) -> LocalGrid:
    """Build a local grid around (lon, lat) without the 50 m minimum cell size."""
    territory_id = find_territory(lon, lat) or "FR"
    t = get_territory(territory_id)
    cx, cy = to_projected(lon, lat, territory_id)
    half_m = half_size_km * 1000.0
    n = max(2, int(round(2 * half_m / cell_size_m)))
    return LocalGrid(
        territory_id=territory_id,
        crs=t.crs_projected,
        x_min=cx - n * cell_size_m / 2,
        y_max=cy + n * cell_size_m / 2,
        cell_size_m=float(cell_size_m),
        n_rows=n,
        n_cols=n,
    )


def _cell_to_lonlat(grid, row: int, col: int) -> tuple[float, float]:
    x, y = grid.cell_center(row, col)
    return to_wgs84(x, y, grid.territory_id)


def _find_ignition_cell(inputs, lon: float, lat: float) -> tuple[int, int] | None:
    """Find the ignition cell closest to the clicked point."""
    n_rows, n_cols = inputs.grid.shape

    try:
        x, y = to_projected(lon, lat, inputs.grid.territory_id)
        r, c = inputs.grid.xy_to_rowcol(x, y)
    except Exception:
        r, c = n_rows // 2, n_cols // 2

    r = max(0, min(n_rows - 1, r))
    c = max(0, min(n_cols - 1, c))

    if inputs.fuel[r, c] != NON_FUEL:
        return (r, c)

    # BFS outward to find nearest combustible cell
    for dist in range(1, max(n_rows, n_cols)):
        for dr in range(-dist, dist + 1):
            for dc in range(-dist, dist + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n_rows and 0 <= nc < n_cols:
                    if abs(dr) == dist or abs(dc) == dist:
                        if inputs.fuel[nr, nc] != NON_FUEL:
                            return (nr, nc)
    return None


def _build_map(grid, ignition_rowcol, result):
    """Build a single folium map with ignition marker and spread zones colored by time."""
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
        st_folium(m, width=700, height=500, key="fire_map")
        return

    n_rows, n_cols = result.affected[1].shape

    # Add cells by time horizon: 0-1h yellow, 1-3h orange, 3-6h red
    zones = [
        (result.affected[1], "0-1 h", ZONE_COLORS["0_1h"], 0.4),
        (result.affected[3] & ~result.affected[1], "1-3 h", ZONE_COLORS["1_3h"], 0.5),
        (result.affected[6] & ~result.affected[3], "3-6 h", ZONE_COLORS["3_6h"], 0.6),
    ]

    for mask, label, color, opacity in zones:
        if not mask.any():
            continue
        rows, cols = np.where(mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            try:
                rlon, rlat = _cell_to_lonlat(grid, r, c)
                folium.CircleMarker(
                    location=[rlat, rlon],
                    radius=3,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=opacity,
                    popup=f"{label} zone",
                ).add_to(m)
            except Exception:
                continue

    st_folium(m, width=700, height=500, key="fire_map")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN UI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    st.set_page_config(page_title="Fire Spread Simulation", page_icon="🔥", layout="wide")
    st.title("🔥 Fire Spread Simulation — Model 2")
    st.caption(
        "Click on the map of France to set the fire ignition point. Weather, fuel and terrain "
        "are fetched for the selected location. Run the simulation to see the simulated spread "
        "zones (+1 / +3 / +6 h). Results stay on the map until you click Reset."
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
        st.sidebar.write(f"**Weather date:** {w.get('date', 'most recent')}")
        st.sidebar.write(f"• Source: {w.get('source', 'N/A')}")
        st.sidebar.write(f"• Temperature: {w.get('temperature_c', 'N/A')}°C")
        st.sidebar.write(f"• Humidity: {w.get('relative_humidity_pct', 'N/A')}%")
        st.sidebar.write(f"• Wind: {w.get('wind_speed_ms', 'N/A')} m/s from {w.get('wind_dir_deg', 'N/A')}°")
        st.sidebar.write(f"• Precip: {w.get('precip_mm_24h', 'N/A')} mm")
        st.sidebar.write("**Terrain:**")
        st.sidebar.write(f"• Elevation: {t.get('elevation_m', 'N/A')} m")
        st.sidebar.write("**Fuel:**")
        st.sidebar.write(f"• Class: {f.get('fuel_class', 'N/A')}")
        st.sidebar.write(f"• Combustible: {'Yes' if f.get('combustible') else 'No'}")

    st.sidebar.markdown("---")
    st.sidebar.warning(
        "⚠️ **Open-Meteo limitation:** Historical weather is only available for past dates. "
        "Future dates cannot be fetched. Leave empty for most recent data."
    )

    # ── Sidebar: date selection ────────────────────────────────────────
    st.sidebar.subheader("📅 Weather date")
    selected_date = st.sidebar.date_input(
        "Select date (historical)", value=None, key="date_input",
        help="Leave empty for most recent available data",
    )
    st.session_state.selected_date = selected_date

    # ── Sidebar: manual weather override ───────────────────────────────
    st.sidebar.subheader("Manual weather override")
    w = (dp or {}).get("weather", {})
    temperature_c = st.sidebar.number_input("Temperature (°C)", value=float(w.get("temperature_c", 30.0)), step=0.5, key="temp_input")
    relative_humidity_pct = st.sidebar.number_input("Relative humidity (%)", value=float(w.get("relative_humidity_pct", 30.0)), step=1.0, key="hum_input")
    wind_speed_ms = st.sidebar.number_input("Wind speed (m/s)", value=float(w.get("wind_speed_ms", 5.0)), step=0.5, key="wind_input")
    wind_dir_deg = st.sidebar.number_input("Wind direction FROM (°)", value=float(w.get("wind_dir_deg", 270.0)), step=1.0, min_value=0.0, max_value=359.0, key="wdir_input")
    precip_mm_24h = st.sidebar.number_input("Precipitation 24 h (mm)", value=float(w.get("precip_mm_24h", 0.0)), step=0.1, key="precip_input")

    cell_size_m = st.sidebar.slider("Cell resolution (m)", 10, 500, 25, 10, key="cell_input")
    half_size_km = st.sidebar.slider("Area half-size (km)", 2, 20, 10, 1, key="area_input")

    # ── Interactive map (ignition point selection) ─────────────────────
    st.subheader("🗺️ Step 1: Select ignition point on the map of France")

    if st.session_state.ignition_lonlat is None:
        st.session_state.ignition_lonlat = (2.5, 46.6)

    lon, lat = st.session_state.ignition_lonlat

    m = folium.Map(location=[lat, lon], zoom_start=6, tiles="OpenStreetMap")
    folium.Marker(
        location=[lat, lon],
        popup=f"Ignition ({lat:.4f}°N, {lon:.4f}°E)",
        icon=folium.Icon(color="darkred", icon="info-sign"),
    ).add_to(m)

    map_data = st_folium(m, width=700, height=500, returned_objects=["last_clicked"], key="ignition_map")

    # Handle map click — fetch data only when user clicks
    if map_data and map_data.get("last_clicked"):
        clicked = map_data["last_clicked"]
        new_lonlat = (float(clicked["lng"]), float(clicked["lat"]))
        if new_lonlat != st.session_state.ignition_lonlat:
            st.session_state.ignition_lonlat = new_lonlat
            st.session_state.simulation_result = None
            st.session_state.dataset_params = None
            st.rerun()

    lon, lat = st.session_state.ignition_lonlat
    st.info(f"**Ignition point:** {lat:.4f}°N, {lon:.4f}°E")

    # Fetch dataset parameters when location changes (after map click)
    if dp is None or abs(dp.get("lat", 999) - lat) > 0.001 or abs(dp.get("lon", 999) - lon) > 0.001 or dp.get("selected_date") != selected_date:
        with st.spinner("Fetching weather, fuel and terrain data..."):
            weather = fetch_weather(lat, lon, selected_date)
            terrain = fetch_terrain(lat, lon)
            fuel = fetch_fuel(lat, lon)
            st.session_state.dataset_params = {
                "lat": lat, "lon": lon, "selected_date": selected_date,
                "weather": weather, "terrain": terrain, "fuel": fuel,
            }
            st.session_state.simulation_result = None
            st.rerun()

    # ── Run simulation ─────────────────────────────────────────────────
    st.sidebar.markdown("---")
    run_btn = st.sidebar.button("▶ Run simulation", type="primary", use_container_width=True)

    if run_btn:
        if st.session_state.dataset_params is None:
            st.error("Please click on the map first to load dataset parameters.")
            return

        grid = make_custom_grid(lon, lat, half_size_km=half_size_km, cell_size_m=float(cell_size_m))

        dp = st.session_state.dataset_params
        w = dp.get("weather", {})

        inputs = None
        data_note = ""
        try:
            # Use selected date if provided, otherwise None (most recent)
            if st.session_state.selected_date:
                start_time_utc = st.session_state.selected_date.isoformat() + "T00:00:00+00:00"
            else:
                start_time_utc = None
            inputs = load_local_inputs(grid, start_time_utc)
            inputs.temperature_c = temperature_c
            inputs.relative_humidity_pct = relative_humidity_pct
            inputs.wind_speed_ms = wind_speed_ms
            inputs.wind_dir_deg = wind_dir_deg
            inputs.precip_mm_24h = precip_mm_24h
            data_note = "✅ Real data: Open-Meteo weather + ESA WorldCover fuel + OpenTopoData terrain"
            st.success(data_note)
        except Exception as exc:
            st.warning(f"⚠️ Real data unavailable ({exc}), using synthetic demo data.")
            # Seed synthetic based on location so different clicks give different fuel patterns
            loc_seed = int(hashlib.md5(f"{lon:.4f},{lat:.4f}".encode()).hexdigest()[:8], 16) % (2**31)
            cfg = SyntheticConfig(
                seed=loc_seed, territory_id=grid.territory_id, lon=lon, lat=lat,
                half_size_km=half_size_km, cell_size_m=float(cell_size_m),
                wind_speed_ms=wind_speed_ms, wind_dir_from_deg=wind_dir_deg,
                temperature_c=temperature_c, relative_humidity_pct=relative_humidity_pct,
                precip_mm_24h=precip_mm_24h,
            )
            inputs = generate_inputs(cfg)
            data_note = "⚠️ Synthetic demo data (real data sources unavailable)"

        ignition = _find_ignition_cell(inputs, lon, lat)
        if ignition is None:
            st.error("No combustible cell found in the selected area.")
            return

        result = simulate(inputs, ignition, seed=42)

        st.session_state.simulation_result = result
        st.session_state.ignition_cell = ignition
        st.session_state.grid = grid

    # ── Simulation results and map ─────────────────────────────────────
    result = st.session_state.simulation_result
    grid = st.session_state.grid
    ignition = st.session_state.ignition_cell

    if result is not None and grid is not None and ignition is not None:
        # Metrics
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

        # Map with spreading fire
        st.subheader("🗺️ Simulated spread on the map")
        _build_map(grid, ignition, result)

        # Legend
        st.markdown("**Legend:** 🟡 0-1 h zone  |  🟠 1-3 h zone  |  🔴 3-6 h zone")

        # Source & limitations
        with st.expander("Source & limitations", expanded=False):
            st.write(f"**Start time (UTC):** {result.start_time_utc}")
            st.write(f"**Grid resolution:** {result.grid_resolution_m} m")
            st.write(f"**Ignition cell:** {ignition}")
            st.write(f"**Sources:** {result.sources}")
            st.write("**Limitations:**")
            for lim in result.limitations:
                st.write(f"- {lim}")

    # ── Reset button ───────────────────────────────────────────────────
    st.markdown("---")
    if st.button("⏹ Reset — run a new simulation", use_container_width=True, key="btn_reset"):
        st.session_state.play = False
        st.session_state.time_step = 0.0
        st.session_state.simulation_result = None
        st.session_state.ignition_cell = None
        st.session_state.grid = None
        st.session_state.dataset_params = None
        st.session_state.selected_date = None
        st.session_state.ignition_lonlat = None
        st.rerun()


if __name__ == "__main__":
    main()
