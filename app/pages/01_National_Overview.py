"""National overview: territories, departments, projected CRS and data availability."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.data_loader import availability_table, department_geojson, departments_table, territories_table
from app.components.map_view import national_map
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

st.pydeck_chart(national_map(selected_territory, selected_department), use_container_width=True)
st.caption("Department outlines: IGN Admin Express COG 2018 via gregoiredavid/france-geojson, simplified for display "
           "(about 200 m), not for measuring. Overseas departments are too small to see at national scale: "
           "choose them in the selectors above. Other overseas collectivities are not covered yet.")

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Territories and metric CRS")
    st.dataframe(territories_table(), hide_index=True, use_container_width=True)
    st.caption("All distances and areas of a territory are computed in its own projected CRS. "
               "Lambert-93 is never applied to overseas territories.")
    with st.expander("Departments by territory"):
        table = departments_table()
        if selected_territory:
            table = table[table["Territory"] == selected_territory]
        st.dataframe(table, hide_index=True, use_container_width=True)
with col2:
    st.subheader("Data layer availability")
    st.dataframe(availability_table(), use_container_width=True)
    st.caption("'Not verified yet' means the layer has not been checked for this territory. "
               "It does not mean there is no data, and it does not mean there is no risk. "
               "Historical fire layers (BDIFF) are not loaded in this version.")
