"""Fire and smoke detection on an image or a video (Model 1), with a choice of engine."""
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from src.models.detection import roboflow_engine as rf
from src.models.detection.predict import draw_detections, find_weights, load_image, run_detection, weights_status
from src.models.detection import youtube
from src.models.detection.video import (analyse_video, read_frame, render_annotated_video, sample_indices,
                                        summarise, video_info)

ENGINE_LOCAL = "Our model (local YOLO11n, trained in this project)"
ENGINE_RF = "Roboflow hosted model (comparison only)"
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]

st.set_page_config(page_title="Fire detection", layout="wide")
st.title("Fire and smoke detection")
st.caption("Model 1, classes smoke and fire. A detection in an image or a video is not a fire location.")


def roboflow_key():
    """API key from the environment, or from Streamlit secrets when deployed. Never from a file in the repository."""
    key = os.environ.get(rf.ENV_KEY)
    if key:
        return key
    try:
        return st.secrets.get(rf.ENV_KEY)
    except Exception:
        return None


# ---------------------------------------------------------------- engine choice and honesty banners
engine = st.radio("Detection engine", [ENGINE_LOCAL, ENGINE_RF], horizontal=True)
weights_path, roboflow_model = None, None

if engine == ENGINE_LOCAL:
    found = find_weights()
    weights_path = found["official"]
    if weights_path is None:
        st.error("No trained weights found at models/detection/best.pt. Train the model first "
                 "(python -m src.models.detection.train).")
        if found["development"]:
            if st.checkbox("Use development weights to test the interface only (NOT a real detector)"):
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
else:
    st.warning(rf.WARNING)
    api_key = roboflow_key()
    if not api_key:
        st.error(f"No API key found. Set the {rf.ENV_KEY} environment variable before starting the app "
                 "(never put the key in a file of the repository).")
        st.stop()
    if not st.checkbox("I agree that the images or video frames I analyse are sent to Roboflow's servers"):
        st.stop()
    roboflow_model = rf.RoboflowModel(api_key=api_key)


def detect(image, thresholds):
    if roboflow_model is not None:
        return run_detection(image, thresholds, model=roboflow_model)
    return run_detection(image, thresholds, weights_path)


c_fire, c_smoke = st.columns(2)
t_fire = c_fire.slider("Confidence threshold, fire", 0.05, 0.95, 0.25, 0.05)
t_smoke = c_smoke.slider("Confidence threshold, smoke", 0.05, 0.95, 0.25, 0.05)
thresholds = {"fire": t_fire, "smoke": t_smoke}

tab_image, tab_video = st.tabs(["Image", "Video"])

# ================================================================ image
with tab_image:
    left, right = st.columns([1, 2])
    with left:
        uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png"], key="image_upload")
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
    else:
        try:
            result = detect(source, thresholds)
        except Exception as exc:
            st.error(f"Detection failed: {type(exc).__name__}: {exc}")
            result = None
        if result is not None:
            if not isinstance(source, Path):
                source.seek(0)
            original, _, _ = load_image(source)  # same loader as the detector: same orientation, boxes line up
            annotated = draw_detections(original, result["detections"])
            with right:
                c1, c2 = st.columns(2)
                c1.image(original, caption="Input", width="stretch")
                c2.image(annotated, caption=f"{len(result['detections'])} detection(s)", width="stretch")
            for w in result["warnings"]:
                (st.warning if result["model_validated"] else st.info)(w)
            st.subheader("Detections")
            if result["detections"]:
                st.dataframe(pd.DataFrame([{"Class": d["class"], "Confidence": d["confidence"],
                                            "Box (x1, y1, x2, y2 px)": d["bbox_xyxy"],
                                            "Geolocation": d["geolocation_status"]} for d in result["detections"]]),
                             hide_index=True, width="stretch")
            geo = result["geolocation"]
            st.markdown(f"**Geolocation status: {geo['status']}.** {geo['note']}")
            st.caption("To simulate a spread, the starting point must be confirmed or entered by a user on the Fire "
                       "Spread page. It is never deduced from an image without reliable GPS.")
            st.markdown(f"Model version: `{result['model_version']}` | image id: `{result['image_id']}` | "
                        f"size: {result['image_size'][0]} x {result['image_size'][1]} px")
            with st.expander("JSON output (with provenance)"):
                st.json(result)
            st.download_button("Download JSON", json.dumps(result, indent=2),
                               file_name=f"detection_{result['image_id']}.json", mime="application/json")

# ================================================================ video
with tab_video:
    source_kind = st.radio("Video source", ["Upload a file", "YouTube link"], horizontal=True, key="video_source")
    video_path, video_name = None, None
    if source_kind == "Upload a file":
        video = st.file_uploader("Video", type=VIDEO_TYPES, key="video_upload")
        if video is not None:
            data = video.getvalue()
            suffix = Path(video.name).suffix.lower() or ".mp4"
            video_path = os.path.join(tempfile.gettempdir(), f"wildfire_{hashlib.sha1(data).hexdigest()[:12]}{suffix}")
            if not os.path.exists(video_path):
                with open(video_path, "wb") as f:
                    f.write(data)
            video_name = video.name
    else:
        st.caption("The video is downloaded temporarily to the machine running the app, analysed, and not stored in "
                   "the repository. Downloading may be restricted by YouTube's terms or by the video's copyright: "
                   f"only analyse videos you are allowed to use. Limit: {youtube.MAX_DURATION_S // 60} minutes, "
                   "single videos only (no playlist, no live stream).")
        url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
        if st.button("Download this video"):
            if not youtube.is_youtube_url(url):
                st.error("Enter a youtube.com or youtu.be link.")
            else:
                try:
                    with st.spinner("Downloading..."):
                        st.session_state["yt_video"] = youtube.download(url, tempfile.gettempdir())
                except youtube.YouTubeError as exc:
                    st.session_state.pop("yt_video", None)
                    st.error(str(exc))
        yt_meta = st.session_state.get("yt_video")
        if yt_meta and os.path.exists(yt_meta["path"]):
            st.success(f"Ready: {yt_meta['title']} ({yt_meta['duration_s'] / 60:.1f} min)")
            video_path, video_name = yt_meta["path"], f"youtube:{yt_meta['id']}"

    v1, v2, v3 = st.columns(3)
    every_s = v1.number_input("Analyse one frame every (seconds)", 0.2, 60.0, 1.0, 0.2)
    max_frames = int(v2.number_input("Maximum frames analysed", 1, 300, 20 if roboflow_model else 60, 1))
    min_consecutive = int(v3.slider("Consecutive frames to confirm", 1, 5, 2))
    if roboflow_model is not None:
        st.info("With the Roboflow engine every analysed frame is one call to their servers: it uses your quota "
                "and takes about a second per frame.")

    if video_path is None:
        st.info("Upload a video or download one from a YouTube link to run the detector on sampled frames.")
    else:
        try:
            info = video_info(video_path)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
            info = None
        if info is not None:
            planned = len(sample_indices(info["n_frames"], info["fps"], every_s, max_frames))
            st.video(video_path)
            st.caption(f"{info['duration_s']:.1f} s, {info['fps']:.1f} fps, {info['width']} x {info['height']} px. "
                       f"{planned} frame(s) will be analysed. Anything between two analysed frames is not looked at.")
            run_key = json.dumps([video_name, os.path.getsize(video_path), engine, every_s, max_frames, thresholds],
                                 sort_keys=True)
            if st.button(f"Run detection on {planned} frame(s)"):
                bar = st.progress(0.0, text="Analysing frames")
                versions = set()

                def per_frame(frame):
                    r = detect(frame, thresholds)
                    versions.add(r["model_version"])
                    return r

                out = analyse_video(video_path, per_frame, every_s, max_frames,
                                    progress=lambda done, total: bar.progress(done / total, text=f"Frame {done}/{total}"))
                bar.empty()
                st.session_state["video_result"] = {"key": run_key, "out": out, "path": video_path, "engine": engine,
                                                    "model_versions": sorted(versions), "thresholds": thresholds}
            res = st.session_state.get("video_result")
            if res is None or res["key"] != run_key:
                if res is not None:
                    st.info("Settings or video changed since the last run: run the detection again.")
            else:
                out, records = res["out"], res["out"]["records"]
                if out["error"]:
                    st.error(out["error"] + f" Partial results below ({len(records)} frame(s) analysed).")
                if records:
                    summary = summarise(records, min_consecutive)
                    st.subheader("Summary")
                    st.dataframe(pd.DataFrame([{
                        "Class": c, "Frames with detection": f"{s['frames_with_detection']} / {s['frames_analysed']}",
                        "First seen (video time, s)": s["first_detection_s"], "Longest run (frames)": s["longest_run"],
                        "Max confidence": s["max_confidence"],
                        "Confirmed": f"yes, from {s['confirmed_from_s']} s" if s["confirmed"] else "no"}
                        for c, s in summary.items()]), hide_index=True, width="stretch")
                    st.caption(f"'Confirmed' means detected in at least {min_consecutive} analysed frame(s) in a row. "
                               "It removes isolated false alarms but not persistent ones (for example a red logo that "
                               "stays on screen). It is not proof of a fire.")

                    st.subheader("Confidence over time")
                    chart = pd.DataFrame({c: [max([d["confidence"] for d in r["detections"] if d["class"] == c],
                                                  default=0.0) for r in records] for c in ("smoke", "fire")},
                                         index=[r["time_s"] for r in records])
                    chart.index.name = "video time (s)"
                    st.line_chart(chart)

                    best = sorted([r for r in records if r["detections"]],
                                  key=lambda r: -max(d["confidence"] for d in r["detections"]))[:6]
                    st.subheader("Strongest frames")
                    if not best:
                        st.info("Nothing detected above the thresholds in the analysed frames. This does not prove "
                                "that there is no fire or smoke.")
                    cols = st.columns(3)
                    for i, r in enumerate(best):
                        frame = read_frame(res["path"], r["frame_index"])
                        if frame is None:
                            continue
                        img = Image.fromarray(frame[..., ::-1])
                        cols[i % 3].image(draw_detections(img, r["detections"]), width="stretch",
                                          caption=f"t = {r['time_s']} s, " + ", ".join(
                                              f"{d['class']} {d['confidence']:.2f}" for d in r["detections"]))
                    st.subheader("Video with detection boxes")
                    st.caption(f"Boxes come from the analysed frames only and are kept for {out['every_s']:g} s after "
                               "each one. Frames in between are labelled, and boxes can lag behind a moving scene: "
                               "use a smaller interval for a closer match. No audio.")
                    if st.button("Render video with boxes"):
                        bar2 = st.progress(0.0, text="Rendering")
                        out_mp4 = os.path.join(tempfile.gettempdir(),
                                               f"wildfire_boxes_{hashlib.sha1(res['key'].encode()).hexdigest()[:12]}.mp4")
                        try:
                            meta_r = render_annotated_video(
                                res["path"], records, out_mp4, hold_s=out["every_s"],
                                progress=lambda d, t: bar2.progress(min(1.0, d / t), text=f"Frame {d}/{t}"))
                            st.session_state["annotated_video"] = {"key": res["key"], **meta_r}
                        except (RuntimeError, ValueError) as exc:
                            st.session_state.pop("annotated_video", None)
                            st.error(f"Could not render the video: {exc}")
                        bar2.empty()
                    ann = st.session_state.get("annotated_video")
                    if ann and ann["key"] == res["key"] and os.path.exists(ann["path"]):
                        if ann["browser_playable"]:
                            st.video(ann["path"])
                        else:
                            st.warning("ffmpeg was not found, so the video uses a format most browsers cannot play. "
                                       "Download it and open it in a video player, or install ffmpeg "
                                       "(brew install ffmpeg) and render again.")
                        with open(ann["path"], "rb") as f:
                            st.download_button("Download video with boxes", f.read(), file_name="detection_boxes.mp4",
                                               mime="video/mp4")
                    with st.expander("All detections"):
                        rows = [{"Video time (s)": r["time_s"], "Frame": r["frame_index"], "Class": d["class"],
                                 "Confidence": d["confidence"], "Box (x1, y1, x2, y2 px)": d["bbox_xyxy"]}
                                for r in records for d in r["detections"]]
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                    export = {"engine": res["engine"], "model_versions": res["model_versions"],
                              "thresholds": res["thresholds"], "video": out["video"], "every_s": out["every_s"],
                              "min_consecutive": min_consecutive, "summary": summary, "records": records,
                              "geolocation_status": "unknown",
                              "note": "Times are positions in the video, not UTC timestamps. No geolocation."}
                    st.download_button("Download JSON", json.dumps(export, indent=2),
                                       file_name="video_detection.json", mime="application/json")
                st.caption("Times are positions in the video, not UTC timestamps. No geolocation is derived from a video.")

st.caption("Details of the evaluation and its limits: docs/evaluation.md and the Data and Methodology page.")
