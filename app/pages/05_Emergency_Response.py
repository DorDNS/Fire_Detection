"""Page 05: Emergency response (not a predictive model).

Pick a fire start point and an hour. The page finds the 5 nearest fire stations and the 10 nearest surveillance cameras
in OpenStreetMap, computes the travel time by road, and, with the spread simulation, shows how big the fire is when the
first crew can arrive and how many residents live in the simulated zone and which animal species were recorded there."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.response import impact, overpass, pipeline, population, routing
from src.response.geo import bbox_area_km2, haversine_m
from src.response.zones import mask_to_geojson, simulate_from_point

try:
    import folium
    from streamlit_folium import st_folium
except ImportError:  # the page still works with typed coordinates
    folium = None
    st_folium = None

DEFAULT_POINT = (44.60, -0.80)  # Landes forest, south of Bordeaux: an arbitrary starting view
ZONE_COLORS = {1: "#d7191c", 3: "#fd8d3c", 6: "#fecc5c"}
MAX_CAMERAS_DRAWN = 400


ROAD_PAD_KM = 1.5
N_STATIONS, N_CAMERAS = 5, 10


def _road_bbox(lat, lon, stations):
    pts = [(lat, lon)] + [(x["lat"], x["lon"]) for x in stations]
    pad = ROAD_PAD_KM / 111.32
    return (min(p[0] for p in pts) - pad, min(p[1] for p in pts) - pad / 0.7,
            max(p[0] for p in pts) + pad, max(p[1] for p in pts) + pad / 0.7)


def compute(lat, lon, hour, vehicle_factor):
    loc = overpass.locate(lat, lon, N_STATIONS, N_CAMERAS)
    stations = list(loc["stations"])
    # Roads are only read in the box that holds the fire point and the stations to route to. If that box is too big
    # for one request, the farthest stations are left out of the routing (kept in the table, without a road time).
    routed = list(stations)
    while routed and bbox_area_km2(_road_bbox(lat, lon, routed)) > overpass.MAX_AREA_KM2:
        routed.pop()
    run = {"point": (lat, lon), "hour": hour, "loc": loc, "stations": stations, "routed": routed, "rows": [],
           "best": None, "graph": None, "roads_note": None, "camera_rows": []}
    for i, c in enumerate(loc["cameras"], 1):
        run["camera_rows"].append({"Rank": i, "Distance (km)": round(c["dist_m"] / 1000, 2), "Kind": c["kind"],
                                   "Camera type": c["camera_type"]})
    if len(routed) < len(stations):
        run["roads_note"] = (f"{len(stations) - len(routed)} of the {len(stations)} nearest stations are too far to "
                             "read the roads between them and the fire in one request: they are listed by straight "
                             "line distance only.")
    g, dist, night, prev, node_of = None, {}, {}, {}, {}
    if routed:
        roads = overpass.fetch_roads(_road_bbox(lat, lon, routed))
        g = routing.build_graph(roads["roads"])
        run["graph"] = g
        src = routing.nearest_node(g, lat, lon) if g.lat else None
        if src is None:
            run["roads_note"] = ("The fire point is more than 1.5 km from any mapped road, or no road was found: "
                                 "move the point closer to a road. Travel times are not available.")
        else:
            dist, prev = routing.dijkstra(g, src[0], hour, vehicle_factor)
            night, _ = routing.dijkstra(g, src[0], 3, vehicle_factor)
    best = None
    for rank, s_ in enumerate(stations, 1):
        row = {"Rank": rank, "Station": s_["name"], "Straight line (km)": round(s_["dist_m"] / 1000, 1),
               "Travel at chosen hour (min)": None, "Travel at 03:00 (min)": None}
        if g is not None and any(s_ is r for r in routed):
            n = routing.nearest_node(g, s_["lat"], s_["lon"])
            if n is not None and n[0] in dist:
                row["Travel at chosen hour (min)"] = round(dist[n[0]] / 60, 1)
                row["Travel at 03:00 (min)"] = round(night.get(n[0], float("nan")) / 60, 1)
                if best is None or dist[n[0]] < best["seconds"]:
                    best = {"station": s_, "node": n[0], "seconds": dist[n[0]], "rank": rank}
        run["rows"].append(row)
    if best:
        edges = routing.path_edges(prev, best["node"])
        run["best"] = {"station": best["station"], "rank": best["rank"], "minutes": best["seconds"] / 60.0,
                       "edges": edges, "route_km": sum(e[2] for e in edges) / 1000.0,
                       "by_hour": {h: routing.route_seconds(edges, h, vehicle_factor) / 60.0 for h in range(24)}}
    run["camera"] = loc["cameras"][0] if loc["cameras"] else None
    return run


def build_map(centre, point, run, sim):
    m = folium.Map(location=list(centre), zoom_start=11 if run else 9, tiles="OpenStreetMap")
    if sim:
        for h in (6, 3, 1):
            gj = mask_to_geojson(sim["grid"], sim["result"].affected[h])
            if gj:
                folium.GeoJson({"type": "Feature", "geometry": gj, "properties": {}}, tooltip=f"Simulated zone +{h} h",
                               style_function=lambda _f, c=ZONE_COLORS[h]: {"color": c, "weight": 1, "fillColor": c,
                                                                           "fillOpacity": 0.35}).add_to(m)
    if run:
        best = run["best"]
        pts_all = [list(point)] if point else []
        for rank, s_ in enumerate(run["stations"], 1):
            is_best = best is not None and s_ is best["station"]
            folium.Marker([s_["lat"], s_["lon"]],
                          tooltip=f"Station {rank}: {s_['name']} ({s_['dist_m'] / 1000:.1f} km straight line)",
                          icon=folium.Icon(color="green" if is_best else "blue", icon="truck", prefix="fa")).add_to(m)
            pts_all.append([s_["lat"], s_["lon"]])
        if best and best["edges"] and run["graph"] is not None:
            g = run["graph"]
            first = best["edges"][0][0]
            pts = [[g.lat[first], g.lon[first]]] + [[g.lat[e[1]], g.lon[e[1]]] for e in best["edges"]]
            folium.PolyLine(pts, color="#006d2c", weight=5, opacity=0.85,
                            tooltip=f"Fastest route: {best['minutes']:.1f} min").add_to(m)
        for rank, c in enumerate(run["loc"]["cameras"], 1):
            folium.CircleMarker([c["lat"], c["lon"]], radius=9, color="#ffffff", weight=2, fill=True,
                                fill_color="#6a3d9a", fill_opacity=0.95,
                                tooltip=f"Camera {rank}: {c['dist_m'] / 1000:.2f} km ({c['kind']})").add_to(m)
            pts_all.append([c["lat"], c["lon"]])
        if len(pts_all) > 1:
            m.fit_bounds(pts_all, padding=(30, 30))
    if point:
        folium.Marker(list(point), tooltip="Fire start point",
                      icon=folium.Icon(color="red", icon="fire", prefix="fa")).add_to(m)
    return m


def main() -> None:
    st.set_page_config(page_title="Emergency Response", layout="wide")
    st.title("Emergency Response")
    st.caption("Nearest fire stations, travel time by road, and what lies inside the simulated fire zone.")
    st.warning("Built on volunteer map data (OpenStreetMap). Not an operational dispatch tool.")

    sb = st.sidebar
    sb.header("Scenario")
    hour = sb.slider("Hour of the day", 0, 23, 8, 1, help="Slows the roads at rush hours (see the note at the bottom).")
    st.session_state.setdefault("resp_point", DEFAULT_POINT)
    st.session_state.setdefault("resp_run", None)
    st.session_state.setdefault("resp_sim", None)
    st.session_state.setdefault("resp_impact", None)
    sb.header("Fire spread simulation")
    use_sim = sb.checkbox("Also simulate the fire spread", value=True,
                          help="Runs the spread model of page 03 from the same point.")
    wind = sb.slider("Wind speed (m/s)", 0.0, 30.0, 8.0, 0.5)
    wind_dir = sb.slider("Wind direction FROM (deg)", 0, 359, 270, 1)
    humidity = sb.slider("Relative humidity (%)", 0, 100, 20, 1)
    temp = sb.slider("Temperature (C)", -10.0, 50.0, 32.0, 0.5)
    half_km = sb.slider("Simulation half size (km)", 1.0, 6.0, 3.0, 0.5)
    cell_m = sb.select_slider("Cell size (m)", options=[50, 100, 150, 200, 250], value=100)

    point = st.session_state["resp_point"]
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**1. Place the fire start point**")
        if st_folium is not None:
            out = st_folium(build_map(point, point, st.session_state["resp_run"], st.session_state["resp_sim"]),
                            height=540, use_container_width=True, returned_objects=["last_clicked"], key="resp_map")
            clicked = (out or {}).get("last_clicked")
            if clicked and (round(clicked["lat"], 5), round(clicked["lng"], 5)) != (round(point[0], 5),
                                                                                     round(point[1], 5)):
                st.session_state["resp_point"] = (clicked["lat"], clicked["lng"])
                st.session_state["resp_run"] = None
                st.session_state["resp_sim"] = None
                st.session_state["resp_impact"] = None
                st.rerun()
            st.caption("Green truck = fastest station, blue = other stations, green line = fastest route, purple dots "
                       "= the 10 nearest surveillance cameras, red/orange/yellow = simulated zone at +1/+3/+6 h.")
        else:
            st.info("Map component not installed (pip install folium streamlit-folium). Type the coordinates instead.")
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", value=float(point[0]), format="%.5f")
        lon = c2.number_input("Longitude", value=float(point[1]), format="%.5f")
        if (round(lat, 5), round(lon, 5)) != (round(point[0], 5), round(point[1], 5)):
            st.session_state["resp_point"] = (lat, lon)
            st.session_state["resp_run"] = None
            st.session_state["resp_sim"] = None
            st.session_state["resp_impact"] = None
            st.rerun()

    with right:
        st.markdown("**2. Compute the response**")
        if st.button("Estimate the response", type="primary"):
            try:
                with st.spinner("Reading OpenStreetMap and computing routes..."):
                    run = compute(point[0], point[1], hour, 1.0)
                st.session_state["resp_run"] = run
                st.session_state["resp_sim"] = None
                st.session_state["resp_impact"] = None
                if use_sim:
                    with st.spinner("Running the spread model..."):
                        grid, result = simulate_from_point(point[0], point[1], half_km, cell_m, wind, wind_dir,
                                                           humidity, temp)
                    st.session_state["resp_sim"] = {"grid": grid, "result": result}
                st.rerun()
            except (overpass.OverpassError, ValueError) as exc:
                st.error(str(exc))

        run, sim = st.session_state["resp_run"], st.session_state["resp_sim"]
        if run:
            loc = run["loc"]
            st.caption(f"Source: {loc['source']}. Fetched {loc['fetched_utc'][:19]} UTC "
                       f"({'cache' if loc['from_cache'] else 'live request'}); OSM timestamp "
                       f"{loc.get('osm_timestamp') or 'unknown'}. Search area grew automatically to "
                       f"{loc['radius_km']:.0f} km of half side. Data (c) OpenStreetMap contributors, ODbL.")
            if not loc["stations"]:
                st.warning("No fire station tagged in OpenStreetMap within 40 km. The area may be poorly mapped.")
            elif not loc["stations_complete"]:
                st.warning(f"Only {len(loc['stations'])} stations found within the largest search area (40 km): the "
                           "list is not complete.")
            if run["roads_note"]:
                st.info(run["roads_note"])
            if run["best"] is not None:
                best = run["best"]
                st.metric("Fastest station by road", best["station"]["name"])
                m1, m2 = st.columns(2)
                m1.metric(f"Travel at {run['hour']:02d}:00", f"{best['minutes']:.1f} min")
                m2.metric("Route length", f"{best['route_km']:.1f} km")
            elif loc["stations"]:
                n0 = loc["stations"][0]
                st.metric("Nearest station (straight line)", n0["name"])
                st.caption(f"{n0['dist_m'] / 1000:.1f} km, no road time available.")

    run, sim = st.session_state["resp_run"], st.session_state["resp_sim"]
    if run and run["rows"]:
        st.subheader("The 5 nearest fire stations (ranked by straight line distance)")
        df = pd.DataFrame(run["rows"])
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Empty travel cells: no road route could be computed (station too far for one road request, not connected "
                   "to the fire point by the mapped roads, or more than 1.5 km from a mapped road).")
    if run and run["best"]:
        best = run["best"]
        st.subheader("Effect of the hour on the fastest route")
        by_hour = pd.DataFrame({"Hour": list(best["by_hour"]), "Travel time (min)": list(best["by_hour"].values())})
        st.line_chart(by_hour.set_index("Hour"))
        st.caption("Same route recomputed at each hour. The best route could change with the hour; this chart does "
                   "not capture that.")

        if sim:
            st.subheader("Fire size when the first crew can arrive")
            area = sim["result"].area_ha
            ctx = pipeline.horizon_context(best["minutes"], area)
            c1, c2 = st.columns(2)
            c1.metric("Road travel time, fastest station", f"{best['minutes']:.1f} min")
            if ctx:
                c2.metric(f"Simulated fire at +{ctx['horizon_h']} h", f"{ctx['area_ha']:.1f} ha")
                st.caption(f"The model only gives the size at +1, +3 and +6 h, so this is the first of those after the "
                           f"crew's road time: an upper bound of the size at arrival. Only the road travel is counted. "
                           f"Detection, alert and departure delays are not included.")
            else:
                c2.metric("Simulated fire", "after +6 h")
            if len({int(sim["result"].affected[h].sum()) for h in (1, 3, 6)}) == 1 \
                    and int(sim["result"].affected[1].sum()) <= 1:
                st.error("The simulated zone is a single cell at every horizon: the spread model did not propagate "
                         "with these settings, so the fire sizes and the numbers below are not meaningful.")

    if sim:
        st.subheader("People and wildlife in the simulated fire zone")
        default_path = (os.environ.get("INSEE_CARREAUX_PATH")
                        or population.find_file(str(ROOT / "data" / "raw" / "insee"))
                        or str(ROOT / "data" / "raw" / "insee" / "Filosofi2021_carreaux_200m_csv.zip"))
        with st.expander("Data file used for residents"):
            insee_path = st.text_input("INSEE 200 m file (npz, CSV, zip, shapefile or GeoPackage)", value=default_path)
            st.caption("Put the file in data/raw/insee/ (ignored by Git) or set INSEE_CARREAUX_PATH. The file name "
                       "tells the year.")
        if st.button("Compute residents and animal species"):
            with st.spinner("Reading the INSEE file and querying GBIF..."):
                st.session_state["resp_impact"] = impact.compute_impact(sim["grid"], sim["result"].affected,
                                                                        insee_path)
        imp = st.session_state.get("resp_impact")
        if imp:
            hmax = max(imp["rows"])
            top = imp["rows"][hmax]
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Zone at +{hmax} h", f"{top['area_ha']:.1f} ha")
            m2.metric("Residents", "n/a" if top["residents"] is None else f"{round(top['residents']):,}".replace(",", " "))
            m3.metric("Animal species observed", "n/a" if top["species"] is None else top["species"])

            st.markdown("**Residents: people who live in the zone (INSEE)**")
            if imp["pop_error"]:
                st.warning(f"Not computed: {imp['pop_error']}")
            else:
                st.dataframe(pd.DataFrame([{"Horizon": f"+{h} h", "Zone (ha)": round(v["area_ha"], 1),
                                            "Residents": round(v["residents"]),
                                            "Estimated (not counted) share": f"{v['imputed_share'] * 100:.0f} %"}
                                           for h, v in sorted(imp["rows"].items())]),
                             hide_index=True, width="stretch")
                st.caption("People living there according to INSEE. Visitors, campers and daytime workers are not "
                           "included. 'Estimated share' is the part of the figure that INSEE itself estimated.")

            st.markdown("**Animals: species that observers have recorded in the zone (GBIF)**")
            if imp["species_error"]:
                st.warning(f"Not computed: {imp['species_error']}")
            else:
                st.dataframe(pd.DataFrame([{"Horizon": f"+{h} h", "Species observed": v["species"],
                                            "Observations": v["records"]} for h, v in sorted(imp["rows"].items())]),
                             hide_index=True, width="stretch")
                st.caption("This is a list of species seen there, not a number of animals. An observation is one "
                           "sighting, and sightings concentrate near roads and towns. No record does not mean no "
                           "animals.")
                if any(v["species_truncated"] for v in imp["rows"].values()):
                    st.caption("GBIF holds more observations than the 1500 read per horizon: species counts are "
                               "minimums.")
                if imp["by_class"]:
                    cc1, cc2 = st.columns(2)
                    cc1.markdown(f"**Species by group, +{hmax} h zone**")
                    cc1.dataframe(pd.DataFrame({"Group": list(imp["by_class"]),
                                                "Species": list(imp["by_class"].values())}),
                                  hide_index=True, width="stretch")
                    cc2.markdown(f"**Most observed species, +{hmax} h zone**")
                    cc2.dataframe(pd.DataFrame(imp["top_species"]).rename(columns={
                        "species": "Species", "records": "Observations", "class": "Group"}),
                        hide_index=True, width="stretch")

    if run:
        st.subheader("The 10 nearest surveillance cameras")
        if run["camera_rows"]:
            st.dataframe(pd.DataFrame(run["camera_rows"]), hide_index=True, width="stretch")
            if not run["loc"]["cameras_complete"]:
                st.warning("Fewer than 10 cameras found within the largest search area (40 km).")
        else:
            st.write("No surveillance camera mapped in OpenStreetMap within 40 km.")
        st.caption("This is only a presence indicator. The cameras come from OpenStreetMap (the data.gouv.fr dataset "
                   "'Caméras de surveillance en France' is an extract of the same source, described by its producer "
                   "as very incomplete). They are general surveillance cameras, not fire detection cameras, so no "
                   "detection time can be deduced from them.")

    with st.expander("Notes and limits"):
        st.markdown(
            "- Travel times follow the mapped roads only: one-way streets, turn restrictions, junction delays and "
            "closures are ignored.\n"
            "- The hour changes the speed with a rough rush hour profile chosen for this prototype. No measured "
            "traffic data is used.\n"
            "- Fire stations and cameras depend on what OpenStreetMap contains. A missing one is not proof of none.\n"
            "- Cameras are general surveillance cameras, not fire detection cameras: no detection time can be deduced "
            "from them.\n"
            "- The fire zone comes from the spread model of page 03, with a synthetic fuel map.\n"
            "- Protected areas and the most probable ignition zones are not included.")


main()
