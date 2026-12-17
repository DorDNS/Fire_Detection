"""National overview: territories, departments, projected CRS and data availability."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import time

import plotly.graph_objects as go
import streamlit as st

from app.components.data_loader import availability_table, department_geojson, departments_table, territories_table
from app.components.map_view import choropleth_map, class_breaks, legend_html, national_map
from src.history.bdiff import load_meta, load_summary
from src.config.settings import load_territories

st.set_page_config(page_title="National overview", layout="wide")
st.title("National overview")
st.caption("Territories come from configs/territories.yaml. Each one has its own projected CRS and data inventory.")

territories = load_territories()
dept_features = sorted((f["properties"] for f in department_geojson()["features"]), key=lambda p: p["code"])

col_a, col_b = st.columns(2)
with col_a:
    t_options = ["All territories"] + [f"{t.territory_id}: {t.name}" for t in territories.values()]
    t_choice = st.selectbox("Territory", t_options)
    selected_territory = None if t_choice == t_options[0] else t_choice.split(":")[0]
with col_b:
    in_scope = [p for p in dept_features if selected_territory in (None, p["territory"])]
    d_options = ["All departments"] + [f"{p['code']}: {p['nom']}" for p in in_scope]
    d_choice = st.selectbox("Department (zoom)", d_options)
    selected_department = None if d_choice == d_options[0] else d_choice.split(":")[0]

LAYERS = ["Departments and territories", "Historical fires (BDIFF)"]
layer = st.radio("Map layer", LAYERS, horizontal=True, key="map_layer")
history = load_summary() if layer == LAYERS[1] else None

if layer == LAYERS[0]:
    st.pydeck_chart(national_map(selected_territory, selected_department))
elif history is None:
    st.info("Historical fires are not built yet. Put the BDIFF exports in data/raw/bdiff/ and run: "
            "python -m src.history.bdiff")
    st.pydeck_chart(national_map(selected_territory, selected_department))
else:
    meta = load_meta() or {}
    y_min, y_max = int(history["year"].min()), int(history["year"].max())
    c0, c1, c2 = st.columns([1, 2, 1])
    view = c0.radio("View", ["Period total", "Timeline"], key="bdiff_view")
    metric = c2.radio("Value", ["Number of fires", "Burned area (ha)"], key="bdiff_metric")
    column, unit = ("n_fires", "fires") if metric == "Number of fires" else ("burned_area_ha", "ha")
    if view == "Period total":
        years = c1.slider("Years", y_min, y_max, (y_min, y_max), key="bdiff_years")
    else:
        year = c1.slider("Year", y_min, y_max, y_max, key="bdiff_year")
        years = (year, year)
        play = c1.button("▶ Play the timeline", key="bdiff_play")

    by_dept = {p["code"]: p for p in dept_features}
    scope = [d for d in history["department"].unique()
             if d in by_dept and selected_territory in (None, by_dept[d]["territory"])
             and selected_department in (None, d)]
    all_reported = history[history["status"] == "reported"]
    yearly = all_reported[all_reported["department"].isin(scope)].groupby("year")[column].sum()
    # Timeline: one colour scale for every year, so years can be compared.
    timeline_breaks = class_breaks(all_reported[column].astype(float))

    def period_layer(first: int, last: int, breaks=None):
        sel = history[history["year"].between(first, last)]
        totals = sel[sel["status"] == "reported"].groupby("department")[column].sum().astype(float)
        gaps = sel[sel["status"] != "reported"].groupby("department")["year"].apply(list)
        values = {d: float(v) for d, v in totals.items()}
        span = f"{first}" if first == last else f"{first}–{last}"
        labels = {}
        for d in sel["department"].unique():
            text = (f"{values[d]:,.0f} {unit}" if d in values else "no data") + f", {span}"
            if d in gaps.index:
                text += f"<br/>no data for {', '.join(map(str, gaps[d]))} (source note)"
            labels[d] = text
        breaks = class_breaks(values.values()) if breaks is None else breaks
        return choropleth_map(values, labels, breaks, selected_territory, selected_department), breaks

    def year_chart(highlight=None):
        colors = ["#e31a1c" if y == highlight else "#9ecae1" for y in yearly.index]
        fig = go.Figure(go.Bar(x=yearly.index, y=yearly.values, marker_color=colors))
        fig.update_layout(height=230, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="year", yaxis_title=metric)
        return fig

    map_slot, legend_slot, title_slot, chart_slot = st.empty(), st.empty(), st.empty(), st.empty()
    if view == "Period total":
        deck, breaks = period_layer(*years)
        map_slot.pydeck_chart(deck)
        legend_slot.markdown(legend_html(breaks, unit, f"0 {unit}"), unsafe_allow_html=True)
        chart_slot.plotly_chart(year_chart(), width="stretch")
    else:
        legend_slot.markdown(legend_html(timeline_breaks, unit, f"0 {unit}"), unsafe_allow_html=True)
        for y in (range(y_min, y_max + 1) if play else [year]):
            deck, _ = period_layer(y, y, timeline_breaks)
            title_slot.markdown(f"**{y}**: {yearly.get(y, 0):,.0f} {unit} in the selected area")
            map_slot.pydeck_chart(deck)
            chart_slot.plotly_chart(year_chart(y), width="stretch", key=f"timeline_chart_{y}")
            if play:
                time.sleep(1.2)
    st.caption(f"Source: BDIFF, bdiff.agriculture.gouv.fr, forest fires {meta.get('year_min', y_min)}–"
               f"{meta.get('year_max', y_max)} ({meta.get('n_fires', 'unknown')} fires), aggregated from communes to "
               "departments; no point location exists in the source. Licence: Licence Ouverte 2.0 on data.gouv.fr, "
               "but the legal notice of the site exports reserves reproduction rights; see docs/bdiff_audit.md. "
               "These are declared past events, not a forecast. A department without events is not a department "
               "without risk, and reporting practices may differ between departments and years. "
               f"Grey: no record in BDIFF ({', '.join(meta.get('departments_without_record', [])) or 'none'}) "
               f"or no data per source note ({'; '.join(f'{d} in {y}' for y, d, _ in meta.get('notes', [])) or 'none'}).")
st.caption("Department outlines: IGN Admin Express COG 2018 via gregoiredavid/france-geojson, simplified for display "
           "(about 200 m), not for measuring. Overseas departments are too small to see at national scale: "
           "choose them in the selectors above. Other overseas collectivities are not covered yet.")

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Territories and metric CRS")
    st.dataframe(territories_table(), hide_index=True)
    st.caption("All distances and areas of a territory are computed in its own projected CRS. "
               "Lambert-93 is never applied to overseas territories.")
    with st.expander("Departments by territory"):
        table = departments_table()
        if selected_territory:
            table = table[table["Territory"] == selected_territory]
        st.dataframe(table, hide_index=True)
with col2:
    st.subheader("Data layer availability")
    st.dataframe(availability_table())
    st.caption("'Not verified yet' means the layer has not been checked for this territory. "
               "It does not mean there is no data, and it does not mean there is no risk. "
               "Historical fires: choose the 'Historical fires (BDIFF)' map layer above.")
