"""Model 3 (extension): relative ignition susceptibility per department. Everything shown is read from files."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.components.data_loader import department_geojson
from app.components.map_view import choropleth_map, legend_html
from src.history.bdiff import load_summary
from src.models.ignition.train import MIN_TRAIN_YEARS, RESULTS_JSON, _metrics, _table, scores_for_year

st.set_page_config(page_title="Ignition susceptibility", layout="wide")
st.title("Relative ignition susceptibility")
st.caption("Which departments have historically reported the most forest fires. A relative ranking, "
           "not a probability, not a forecast and not an alert.")

if not RESULTS_JSON.exists():
    st.warning("Not available: the baseline has not been computed. It needs the BDIFF department summary. Run "
               "`python -m src.history.bdiff` then `python -m src.models.ignition.train`.")
    st.stop()

r = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
k = r["top_k"]
scores = pd.DataFrame(r["scores"])
names = {f["properties"]["code"]: f["properties"]["nom"] for f in department_geojson()["features"]}
scores.insert(1, "name", scores["department"].map(names))

c1, c2, c3 = st.columns(3)
c1.metric("Ranking for", r["scored_year"])
c2.metric("Departments ranked", len(scores))
c3.metric("Method", "Historical frequency")

st.subheader("Timeline: predicted ranking vs fires actually reported")
st.caption("Left: relative susceptibility for the year, computed only from the years before it. "
           "Right: fires reported that year, ranked the same way. The closer the two maps, the better the ranking held.")

summary = load_summary()
table = _table(summary)
first_scored = int(min(table.columns)) + MIN_TRAIN_YEARS
last_year = int(max(table.columns))
c_year, c_play = st.columns([4, 1])
year = c_year.slider("Year", first_scored, last_year + 1, last_year, key="ign_year",
                     help=f"{last_year + 1}: prediction only, not observed yet")
play = c_play.button("▶ Play", key="ign_play")
breaks = [20.0, 40.0, 60.0, 80.0, 100.0]


def percentile(series: pd.Series) -> dict:
    s = series.dropna()
    return (s.rank(pct=True) * 100).to_dict()


def year_maps(y: int):
    predicted = scores_for_year(table, y)["historical_frequency"]
    p_values = percentile(predicted)
    p_labels = {d: f"Predicted rank {int(predicted.rank(ascending=False, method='min')[d])} of {predicted.notna().sum()}"
                   f"<br/>{v:g} fires per year before {y}" for d, v in predicted.dropna().items()}
    if y in table.columns:
        observed = table[y]
        o_values = percentile(observed)
        o_labels = {d: f"{int(v)} fires reported in {y}" for d, v in observed.dropna().items()}
        o_labels.update({d: f"no data in {y} (source note)" for d in observed[observed.isna()].index})
        m = _metrics(predicted, observed, k)
        note = (f"**{y}**: Spearman {m['spearman']:.2f}, top-{k} overlap {m[f'top{k}_overlap']:.0%} "
                f"(prediction from {int(min(table.columns))}–{y - 1})")
    else:
        o_values, o_labels = {}, {d: f"{y} not observed yet" for d in predicted.index}
        note = f"**{y}**: prediction only (from {int(min(table.columns))}–{y - 1}), nothing observed yet"
    return (choropleth_map(p_values, p_labels, breaks), choropleth_map(o_values, o_labels, breaks), note)


note_slot = st.empty()
left, right = st.columns(2)
left.markdown("**Predicted relative susceptibility**")
right.markdown("**Fires actually reported**")
left_slot, right_slot = left.empty(), right.empty()
for y in (range(first_scored, last_year + 2) if play else [year]):
    left_map, right_map, note = year_maps(y)
    note_slot.markdown(note)
    left_slot.pydeck_chart(left_map)
    right_slot.pydeck_chart(right_map)
    if play:
        time.sleep(1.2)
st.markdown(legend_html(breaks, "(percentile)", None), unsafe_allow_html=True)

st.subheader(f"Does the ranking hold on later years? Temporal validation {r['test_years'][0]}–{r['test_years'][-1]}")
st.write(f"Each test year is ranked from earlier years only (history starts in {r['train_years_first']}), "
         "then compared with the fires actually reported that year.")
mean = pd.DataFrame(r["mean"]).T.drop(columns="n_departments").round(3)
mean.columns = ["Spearman rank correlation", f"Top-{k} overlap", f"Top-{k} share of fires"]
st.dataframe(mean, width="stretch")
st.caption(f"historical_frequency: the score of this page. last_year: persistence of the previous year. "
           f"no_skill: same score everywhere (reference). Top-{k} overlap: share of the observed top {k} departments "
           f"found in the predicted top {k}. Values from data/reference/ignition_baseline.json, generated "
           f"{r['generated_utc'][:10]}.")
with st.expander("Per test year"):
    rows = [{"year": y, "method": m, **v} for y, d in r["per_year"].items() for m, v in d.items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")

st.subheader("Ranking")
st.dataframe(scores, hide_index=True, width="stretch")

st.subheader("Biases and limits")
st.markdown("""
- **Relative susceptibility**: a rank between departments, never a probability of fire.
- **Fire history only**: no weather, vegetation, terrain or human pressure.
- **Non-observations**: departments with no BDIFF record (e.g. Paris, French Guiana) are not ranked;
  a year without record is not proof that no fire occurred.
- **Reporting differs between territories and years**: counts reflect both fires and how they are declared.
- Department units are large: the ranking says nothing about a given commune or forest.
""")
st.caption("Source: BDIFF, bdiff.agriculture.gouv.fr. Licence terms to confirm (see docs/bdiff_audit.md).")
