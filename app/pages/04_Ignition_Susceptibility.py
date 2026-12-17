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
st.caption("Which departments have historically reported the most forest fires, and what this history predicts. "
           "A relative ranking and expected counts, not a probability and not an alert.")

if not RESULTS_JSON.exists():
    st.warning("Not available: the baseline has not been computed. It needs the BDIFF department summary. Run "
               "`python -m src.history.bdiff` then `python -m src.models.ignition.train`.")
    st.stop()

r = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
k = r["top_k"]
scores = pd.DataFrame(r["scores"])
names = {f["properties"]["code"]: f["properties"]["nom"] for f in department_geojson()["features"]}
scores.insert(1, "name", scores["department"].map(names))

fc = r["forecast"]
horizons = {int(h): v["historical_frequency"] for h, v in r["horizon_metrics"].items()}
RELIABILITY_HELP = "Share of department pairs put in the right order: the department ranked higher really had more fires. 50 % = chance, 100 % = perfect."
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Model reliability ({r['test_years'][0]}–{r['test_years'][-1]})",
          f"{r['mean']['historical_frequency']['reliability_pairs']:.0%}", "chance = 50 %", delta_color="off",
          help=RELIABILITY_HELP)
c2.metric("Observed years", f"{r['train_years_first']}–{fc['last_observed_year']}")
c3.metric("Prediction years", f"{fc['years'][0]}–{fc['years'][-1]}")
c4.metric("Departments ranked", len(fc["departments"]))
st.caption(f"In {r['test_years'][0]}–{r['test_years'][-1]}, the model put "
           f"{r['mean']['historical_frequency']['reliability_pairs']:.0%} of department pairs in the right order and found "
           f"{r['mean']['historical_frequency'][f'top{k}_overlap']:.0%} of the {k} most affected departments. "
           "Method: historical frequency.")

st.subheader("Timeline")
first_year_label = r["train_years_first"]
first_year_label_valid = first_year_label + MIN_TRAIN_YEARS
st.caption(f"{first_year_label}–{fc['last_observed_year']}: fires actually reported, with a check of how well the "
           f"ranking built from earlier years matched them (short history before {first_year_label_valid}). "
           f"{fc['years'][0]}–{fc['years'][-1]}: predictions only.")

summary = load_summary()
table = _table(summary)
first_year = int(min(table.columns))
last_year = fc["last_observed_year"]
c_year, c_play = st.columns([4, 1])
year = c_year.slider("Year", first_year, fc["years"][-1], last_year, key="ign_year",
                     help=f"{fc['years'][0]}–{fc['years'][-1]}: predictions only, nothing observed yet")
play = c_play.button("▶ Play", key="ign_play")
breaks = [20.0, 40.0, 60.0, 80.0, 100.0]
forecast_df = pd.DataFrame(fc["departments"])
forecast_df.insert(1, "name", forecast_df["department"].map(names))


def percentile(series: pd.Series) -> dict:
    s = series.dropna()
    return (s.rank(pct=True) * 100).to_dict()


def future_year(y: int):
    values = dict(zip(forecast_df["department"], forecast_df["relative_susceptibility_percentile"] * 100))
    labels = {row.department: f"Predicted rank {row.rank} of {len(forecast_df)}<br/>expected {row.expected_fires:g} fires "
                              f"(usually {row.usual_low_p10:g}–{row.usual_high_p90:g})"
              for row in forecast_df.itertuples()}
    return choropleth_map(values, labels, breaks)


header = st.empty()
metrics_slot = st.empty()
maps_slot = st.empty()
for y in (range(first_year, fc["years"][-1] + 1) if play else [year]):
    with maps_slot.container():
        if y <= last_year:
            observed = table[y]
            o_labels = {d: f"{int(v)} fires reported in {y}" for d, v in observed.dropna().items()}
            o_labels.update({d: f"no data in {y} (source note)" for d in observed[observed.isna()].index})
            header.markdown(f"### {y} · fires actually reported")
            with metrics_slot.container():
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Fires reported", f"{int(observed.sum()):,}")
                m2.metric("Departments with fires", int((observed > 0).sum()))
                if y == first_year:
                    m3.metric("Model reliability this year", "n/a", "first year of the data", delta_color="off")
                else:
                    m = _metrics(scores_for_year(table, y)["historical_frequency"], observed, k)
                    n_hist = y - first_year
                    note = f"from {n_hist} earlier year{'s' if n_hist > 1 else ''}" + (", short history" if n_hist < MIN_TRAIN_YEARS else "")
                    m3.metric("Model reliability this year", f"{m['reliability_pairs']:.0%}", note, delta_color="off",
                              help=RELIABILITY_HELP)
                    m4.metric(f"Top-{k} departments found", f"{m[f'top{k}_overlap']:.0%}")
            st.pydeck_chart(choropleth_map(percentile(observed), o_labels, breaks), key=f"obs_{y}")
        else:
            h = y - last_year
            hm = horizons.get(h, horizons[max(horizons)])
            header.markdown(f"### {y} · prediction only ({h} year{'s' if h > 1 else ''} ahead)")
            with metrics_slot.container():
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Expected fires, all departments", f"{fc['national_expected_fires']:,.0f}",
                          f"usually {fc['national_p10']:,.0f}–{fc['national_p90']:,.0f}", delta_color="off")
                m2.metric(f"Expected reliability, {h} year{'s' if h > 1 else ''} ahead", f"{hm['reliability_pairs']:.0%}",
                          "chance = 50 %", delta_color="off", help=RELIABILITY_HELP)
                m3.metric(f"Expected top-{k} found", f"{hm[f'top{k}_overlap']:.0%}")
                m4.metric("Expected error per department", f"{hm['mae_fires']:.1f} fires")
            st.pydeck_chart(future_year(y), key=f"fc_{y}")
    if play:
        time.sleep(1.2)
st.markdown(legend_html(breaks, "(percentile)", None), unsafe_allow_html=True)
st.caption(f"Expected reliability for {fc['years'][0]}–{fc['years'][-1]} is measured on past years predicted 1 to "
           f"{max(horizons)} years ahead. The expected values are the same every future year: the historical frequency "
           f"does not change without new observations, and no weather or climate scenario is used.")

st.subheader(f"Predicted top {k} departments, {fc['years'][0]}–{fc['years'][-1]}")
st.dataframe(forecast_df.head(k)[["rank", "department", "name", "expected_fires", "usual_low_p10", "usual_high_p90"]]
             .rename(columns={"expected_fires": "expected fires / year", "usual_low_p10": "usual low (p10)",
                              "usual_high_p90": "usual high (p90)"}), hide_index=True, width="stretch")

st.subheader("Reliability by horizon")
hz = pd.DataFrame({h: {"Reliability (%)": round(v["reliability_pairs"] * 100),
                       f"Top-{k} found (%)": round(v[f"top{k}_overlap"] * 100),
                       "Spearman": round(v["spearman"], 3), "Mean error (fires)": round(v["mae_fires"], 1)}
                   for h, v in horizons.items()}).T
hz.index.name = "years ahead"
st.line_chart(hz[["Reliability (%)", f"Top-{k} found (%)"]], y_label="%")
st.dataframe(hz, width="stretch")
st.caption("Reliability decreases slowly with the horizon; 50 % would mean the ranking is no better than chance.")

st.subheader(f"Does the ranking hold on later years? Temporal validation {r['test_years'][0]}–{r['test_years'][-1]}")
st.write(f"Each test year is ranked from earlier years only (history starts in {r['train_years_first']}), "
         "then compared with the fires actually reported that year.")
mean = pd.DataFrame(r["mean"]).T.drop(columns="n_departments").round(3)
mean.columns = ["Reliability (pairs in right order)", "Spearman rank correlation", f"Top-{k} overlap",
                f"Top-{k} share of fires", "Mean error (fires)"]
st.dataframe(mean, width="stretch")
st.caption(f"historical_frequency: the score of this page. last_year: persistence of the previous year. "
           f"no_skill: same score everywhere (reference; its error is that of predicting 0). Top-{k} overlap: share of the observed top {k} departments "
           f"found in the predicted top {k}. Values from data/reference/ignition_baseline.json, generated "
           f"{r['generated_utc'][:10]}.")
with st.expander("Per test year"):
    rows = [{"year": y, "method": m, **v} for y, d in r["per_year"].items() for m, v in d.items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")

with st.expander(f"Full predicted ranking, {fc['years'][0]}–{fc['years'][-1]}"):
    st.dataframe(forecast_df, hide_index=True, width="stretch")

st.subheader("Biases and limits")
st.markdown(f"""
- **Relative susceptibility**: a rank between departments, never a probability of fire.
- **Fire history only**: no weather, vegetation, terrain, human pressure or climate scenario. The {fc['years'][0]}–{fc['years'][-1]}
  predictions repeat the past average; a very dry or wet year will differ.
- **Non-observations**: departments with no BDIFF record (e.g. Paris, French Guiana) are not ranked;
  a year without record is not proof that no fire occurred.
- **Reporting differs between territories and years**: counts reflect both fires and how they are declared. The number
  of departments reporting at least one fire grows over the period (see docs/bdiff_audit.md).
- Department units are large: the ranking says nothing about a given commune or forest.
""")
st.caption("Source: BDIFF, bdiff.agriculture.gouv.fr. Licence terms to confirm (see docs/bdiff_audit.md).")
