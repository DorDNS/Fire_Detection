"""Fire and smoke detection on a video: sample frames, run any detector, summarise over time.

The detector is injected as a function frame_bgr -> result dict (see predict.run_detection), so this module works
with our local model and with the optional Roboflow engine, and can be tested without any model.

A video detection is NOT a fire location: the time is the position in the video (frame / fps), not a UTC timestamp,
and no geolocation is derived. Sampling means that anything between two sampled frames is not looked at.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

CLASSES = ("smoke", "fire")


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # opencv comes with ultralytics (requirements-detection.txt)
        raise RuntimeError("OpenCV is required for video: pip install -r requirements-detection.txt") from exc
    return cv2


def video_info(path: str) -> dict:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open this video file (unsupported codec or corrupted file).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or n_frames <= 0:
        raise ValueError("The video does not report a frame rate or a frame count, it cannot be sampled reliably.")
    return {"fps": fps, "n_frames": n_frames, "width": width, "height": height, "duration_s": n_frames / fps}


def sample_indices(n_frames: int, fps: float, every_s: float, max_frames: int) -> List[int]:
    """Frame indices spaced every_s seconds, at most max_frames of them, spread over the whole video."""
    if n_frames <= 0 or fps <= 0 or every_s <= 0 or max_frames <= 0:
        return []
    step = max(1, round(every_s * fps))
    indices = list(range(0, n_frames, step))
    if len(indices) > max_frames:  # keep the whole duration covered instead of cutting the end
        stride = len(indices) / max_frames
        indices = [indices[int(i * stride)] for i in range(max_frames)]
    return indices


def read_frame(path: str, index: int):
    """One BGR frame by index, or None."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
    finally:
        cap.release()
    return frame if ok else None


def analyse_video(path: str, detect_fn: Callable, every_s: float = 1.0, max_frames: int = 60,
                  progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Run detect_fn on sampled frames. Stops at the first failing frame and keeps what was done (see "error")."""
    info = video_info(path)
    indices = sample_indices(info["n_frames"], info["fps"], every_s, max_frames)
    records: List[dict] = []
    error = None
    for i, idx in enumerate(indices):
        frame = read_frame(path, idx)
        if frame is None:
            continue
        try:
            result = detect_fn(frame)
        except Exception as exc:  # e.g. API quota or network: keep partial results, never hide it
            error = f"Stopped at frame {idx} ({idx / info['fps']:.1f} s): {type(exc).__name__}: {exc}"
            break
        records.append({"frame_index": idx, "time_s": round(idx / info["fps"], 3),
                        "detections": [{"class": d["class"], "confidence": d["confidence"], "bbox_xyxy": d["bbox_xyxy"]}
                                       for d in result["detections"]]})
        if progress:
            progress(i + 1, len(indices))
    return {"video": info, "every_s": every_s, "n_sampled_planned": len(indices), "records": records, "error": error}


def summarise(records: List[dict], min_consecutive: int = 2) -> Dict[str, dict]:
    """Per class: detections over time. A class is "confirmed" when it appears in at least min_consecutive sampled
    frames in a row, which removes isolated false alarms but NOT persistent ones (a logo stays in every frame)."""
    out = {}
    for cls in CLASSES:
        hit = [any(d["class"] == cls for d in r["detections"]) for r in records]
        conf = [max([d["confidence"] for d in r["detections"] if d["class"] == cls], default=0.0) for r in records]
        run, best, confirmed_at = 0, 0, None
        for k, h in enumerate(hit):
            run = run + 1 if h else 0
            best = max(best, run)
            if run >= min_consecutive and confirmed_at is None:
                confirmed_at = records[k - min_consecutive + 1]["time_s"]
        first = next((r["time_s"] for r, h in zip(records, hit) if h), None)
        out[cls] = {"frames_with_detection": int(sum(hit)), "frames_analysed": len(records),
                    "first_detection_s": first, "max_confidence": round(max(conf, default=0.0), 4),
                    "longest_run": best, "confirmed": confirmed_at is not None, "confirmed_from_s": confirmed_at}
    return out


# ------------------------------------------------------------------ video with the detection boxes drawn
BOX_BGR = {"smoke": (200, 110, 70), "fire": (40, 40, 220)}  # BGR of the image page colours


def find_ffmpeg() -> Optional[str]:
    """ffmpeg from the PATH, else the binary bundled with the optional imageio-ffmpeg package."""
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class _Writer:
    """Writes BGR frames. H.264 through ffmpeg when available (plays in every browser), else OpenCV mp4v, which
    most browsers cannot play (the file can still be downloaded)."""

    def __init__(self, out_path: str, size: tuple, fps: float, ffmpeg_exe: Optional[str]):
        import subprocess

        self.size, self._proc, self._cv = size, None, None
        if ffmpeg_exe:
            cmd = [ffmpeg_exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.4f}", "-i", "-", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            self.encoder, self.browser_playable = "ffmpeg-h264", True
        else:
            cv2 = _cv2()
            self._cv = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self._cv.isOpened():
                raise RuntimeError("No video encoder available (install ffmpeg: brew install ffmpeg).")
            self.encoder, self.browser_playable = "opencv-mp4v", False

    def write(self, frame) -> None:
        if self._proc is not None:
            self._proc.stdin.write(frame.tobytes())
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            err = self._proc.stderr.read().decode(errors="replace")
            if self._proc.wait() != 0:
                raise RuntimeError("ffmpeg failed: " + err.strip()[-300:])
        else:
            self._cv.release()


def render_annotated_video(path: str, records: List[dict], out_path: str, hold_s: float, max_width: int = 960,
                           ffmpeg_exe: Optional[str] = "auto", progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Copy the video and draw the boxes found on the analysed frames (no audio).

    Detection only ran on the analysed frames. A box set is kept for hold_s seconds after the frame where it was
    found, so boxes can lag behind a moving scene. After that nothing is drawn and the frame is labelled as not
    analysed: the output never shows boxes that no analysis supports."""
    cv2 = _cv2()
    info = video_info(path)
    fps, w, h = info["fps"], info["width"], info["height"]
    scale = min(1.0, max_width / w)
    ow, oh = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
    exe = find_ffmpeg() if ffmpeg_exe == "auto" else ffmpeg_exe
    recs = sorted(records, key=lambda r: r["frame_index"])
    hold_frames = max(1, round(hold_s * fps))
    writer = _Writer(out_path, (ow, oh), fps, exe)
    cap = cv2.VideoCapture(str(path))
    ptr, cur, n = -1, None, 0
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            while ptr + 1 < len(recs) and recs[ptr + 1]["frame_index"] <= i:
                ptr += 1
                cur = recs[ptr]
            if (ow, oh) != (w, h):
                frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
            age = i - cur["frame_index"] if cur is not None else None
            if cur is not None and age < hold_frames:
                for d in cur["detections"]:
                    x1, y1, x2, y2 = (int(round(v * scale)) for v in d["bbox_xyxy"])
                    color = BOX_BGR.get(d["class"], (0, 0, 0))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, ow // 400))
                    label = f"{d['class']} {d['confidence']:.2f}"
                    cv2.putText(frame, label, (x1 + 2, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                                cv2.LINE_AA)
                note = "analysed frame" if age == 0 else f"boxes held from t={cur['time_s']:.1f}s"
            else:
                note = "not analysed"
            cv2.putText(frame, f"t={i / fps:.1f}s  {note}", (8, oh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            n += 1
            i += 1
            if progress and n % 30 == 0:
                progress(n, info["n_frames"])
    finally:
        cap.release()
        writer.close()
    return {"path": out_path, "frames": n, "encoder": writer.encoder, "browser_playable": writer.browser_playable,
            "size": [ow, oh], "hold_s": hold_s}
