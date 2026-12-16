"""Fire and smoke detection on an uploaded image (Model 1)."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.models.detection.predict import draw_detections, find_weights, load_image, run_detection, weights_status

st.set_page_config(page_title="Fire detection", layout="wide")
st.title("Fire and smoke detection")
st.caption("Model 1: YOLO11n, classes smoke and fire. An image detection is not a fire location.")

# ---------------------------------------------------------------- weights and honesty banner
found = find_weights()
weights_path = found["official"]
if weights_path is None:
    st.error("No trained weights found at models/detection/best.pt. Train the model first "
             "(python -m src.models.detection.train).")
    if found["development"]:
        use_dev = st.checkbox("Use development weights to test the interface only (NOT a real detector)")
        if use_dev:
            weights_path = st.selectbox("Development weights", found["development"])
    if weights_path is None:
        st.stop()

status = weights_status(weights_path)
if not status["validated"]:
    st.error("These weights have no training record (train_info.json). Detections below are NOT reliable "
             "and must not be presented as results.")
else:
    st.success(f"Weights with training record: {status['train_info']['created_utc'][:10]}, "
               f"image size {status['train_info']['imgsz']}, classes smoke and fire.")
    if status["metrics"] is None:
        st.warning("No evaluation report yet (models/detection/metrics.json): per-class reliability is unknown.")
    else:
        st.dataframe(pd.DataFrame(status["metrics"]["per_class"]).T, width="stretch")
        st.caption("Metrics measured on the held-out test split of D-Fire (see docs/evaluation.md for limits).")

# ---------------------------------------------------------------- inputs
left, right = st.columns([1, 2])
with left:
    st.subheader("Settings")
    t_fire = st.slider("Confidence threshold, fire", 0.05, 0.95, 0.25, 0.05)
    t_smoke = st.slider("Confidence threshold, smoke", 0.05, 0.95, 0.25, 0.05)
    uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
    local = None
    test_dir = ROOT / "data" / "processed" / "dfire_small" / "test" / "images"
    if uploaded is None and test_dir.exists():
        samples = sorted(random.Random(0).sample(sorted(p.name for p in test_dir.glob("*.jpg")), 30))
        pick = st.selectbox("or a test-split image (local data only)", ["None"] + samples)
        local = None if pick == "None" else test_dir / pick

source = uploaded if uploaded is not None else local
if source is None:
    with right:
        st.info("Upload an image to run the detector.")
    st.stop()

# ---------------------------------------------------------------- run
result = run_detection(source, {"fire": t_fire, "smoke": t_smoke}, weights_path)
if not isinstance(source, Path):
    source.seek(0)
original, _, _ = load_image(source)  # same loader as the detector: same EXIF orientation, so boxes line up
annotated = draw_detections(original, result["detections"])

with right:
    c1, c2 = st.columns(2)
    c1.image(original, caption="Input", width="stretch")
    c2.image(annotated, caption=f"{len(result['detections'])} detection(s)", width="stretch")

for w in result["warnings"]:
    (st.warning if result["model_validated"] else st.info)(w)

st.subheader("Detections")
if result["detections"]:
    st.dataframe(pd.DataFrame([{"Class": d["class"], "Confidence": d["confidence"], "Box (x1, y1, x2, y2 px)": d["bbox_xyxy"],
                                "Geolocation": d["geolocation_status"]} for d in result["detections"]]),
                 hide_index=True, width="stretch")

geo = result["geolocation"]
st.markdown(f"**Geolocation status: {geo['status']}.** {geo['note']}")
st.caption("To simulate a spread, the starting point must be confirmed or entered by a user on the Fire Spread page. "
           "It is never deduced from an image without reliable GPS.")
st.markdown(f"Model version: `{result['model_version']}` | image id: `{result['image_id']}` | "
            f"size: {result['image_size'][0]} x {result['image_size'][1]} px")
with st.expander("JSON output (with provenance)"):
    st.json(result)
st.download_button("Download JSON", json.dumps(result, indent=2), file_name=f"detection_{result['image_id']}.json",
                   mime="application/json")
