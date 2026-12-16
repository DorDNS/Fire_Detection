"""Wildfire platform: home page. Run with: streamlit run app/Home.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.components.data_loader import model_status

st.set_page_config(page_title="Wildfire platform", layout="wide")
st.title("Wildfire detection and spread platform")
st.caption("Prototype for France (mainland, Corsica and overseas territories). Not an official alert system.")

st.markdown(
    """
This prototype brings together three building blocks:

1. **Fire and smoke detection**: finds flames and smoke in an image and returns boxes with confidence scores.
2. **Fire spread estimation**: simplified cellular automaton that shows which cells may be affected
   after 1, 3 and 6 hours, from a confirmed starting point.
3. **Ignition susceptibility** (optional extension): relative susceptibility of an area to a fire start.

Use the pages in the sidebar. Every output shows its sources, resolution, date and limits.
"""
)

st.subheader("Current status")
st.dataframe(pd.DataFrame(model_status()), hide_index=True, use_container_width=True)

st.subheader("What this prototype does not do")
st.markdown(
    """
- It is **not** an official alert tool and must not be used for rescue decisions.
- An image detection is **not** a GPS fire location: the starting point of a simulation must be confirmed by a user.
- A satellite thermal anomaly is an observation to confirm, not proof of a fire.
- The spread model is a simplified, uncalibrated simulation. Results are scenarios, not validated forecasts.
- "Not verified yet" for a data layer means it has not been checked. It does not mean there is no data, and it does not mean there is no risk.
"""
)
