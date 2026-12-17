"""Data and methodology: sources, licences, evaluation protocol and limits. Everything shown is read from files."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.components.data_loader import availability_table, datasets_used, evaluation_summary, model_status

st.set_page_config(page_title="Data and methodology", layout="wide")
st.title("Data and methodology")
st.caption("Where the data comes from, under which terms, how the detector was evaluated and what it cannot tell you.")

# ------------------------------------------------------------------ datasets
catalog = datasets_used()
st.subheader("Datasets and assets used")
st.caption(f"Licence information was read on {catalog['checked_on']}. {catalog['checked_note']}")
table = pd.DataFrame([{"Name": d["name"], "Producer": d["producer"], "Licence (as read)": d["licence"],
                       "Licence status": d["licence_status"], "Downloaded": d["downloaded"], "Used for": d["use"],
                       "Limits": d["limits"]} for d in catalog["datasets"]])
st.dataframe(table, hide_index=True, width="stretch")
st.caption("A licence marked 'to verify' or 'unclear' has not been confirmed. Do not redistribute the data or the "
           "derived weights before checking it. Raw images and heavy data are never stored in Git.")

# ------------------------------------------------------------------ detector
st.subheader("Fire and smoke detector")
for row in model_status()[:1]:
    st.write(f"**{row['Module']}**: {row['Status']}")

summary = evaluation_summary()
if summary is None:
    st.warning("No evaluation report found (models/detection/metrics.json). Reliability is unknown. "
               "Run: python -m src.models.detection.evaluate")
else:
    st.write(f"Evaluated on the **{summary['split']}** split, {summary['n_images']} images, model "
             f"`{summary['model_version']}`, report generated {summary['created_utc'][:10]}.")
    per_class = pd.DataFrame(summary["per_class"]).T
    per_class.loc["all"] = [summary["overall"][k] for k in per_class.columns]
    st.dataframe(per_class.round(3), width="stretch")
    st.caption("Ultralytics validation protocol. Precision and recall are taken at the confidence that maximises F1, "
               "not at the thresholds used on the detection page.")

    default = summary["default_thresholds"]["fire"]
    key = f"{default:.2f}"
    if key in summary["operating_points"]:
        op = summary["operating_points"][key]
        st.write(f"At the default confidence threshold ({key}), per image: is there at least one detection of the class?")
        img = pd.DataFrame(op["image_level"]).T[["precision", "recall", "tp", "fp", "fn", "tn"]]
        st.dataframe(img.round(3), width="stretch")
        st.caption("Box level scores (IoU 0.5) are lower than image level scores, partly because the predicted boxes "
                   "and the annotators' boxes are often drawn differently for the same smoke or flames.")
    with st.expander("Known limits of this evaluation"):
        for item in summary["limitations"]:
            st.markdown(f"- {item}")

with st.expander("How the train, validation and test splits were built"):
    st.markdown(
        """
- The official D-Fire train and test split was **not** used: many test images have a near-duplicate in the train set.
- Images were grouped by visual similarity (small grayscale thumbnails), and whole groups were assigned to train,
  validation or test (80, 10, 10 percent, fixed seed).
- The grouping is a heuristic: some leakage may remain. The test split was never used to choose the model checkpoint.
- Training used a reduced subset, a small image size and few epochs, and had not converged. See `docs/evaluation.md`.
"""
    )

# ------------------------------------------------------------------ planned data
st.subheader("Data planned for the spread model")
st.dataframe(availability_table())
st.caption("Weather, land cover and terrain sources are planned but their availability and licences are not verified "
           "yet. 'Not verified yet' does not mean there is no data, and does not mean there is no risk.")

# ------------------------------------------------------------------ limits
st.subheader("What the outputs mean")
st.markdown(
    """
- A detection means that part of an image looks like flames or smoke. It is **not** a fire location: without a
  reliable GPS the position stays unknown, and a GPS stored in an image is the camera position.
- No detection does **not** prove that there is no fire or smoke.
- The confidence score is not a probability of fire.
- The detector was trained on web and surveillance images, not specifically on French landscapes.
- This prototype is not an official alert tool and must not be used for rescue decisions.
"""
)
st.caption("Details: docs/evaluation.md and docs/data_catalog.md in the repository.")
