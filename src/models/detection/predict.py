"""OWNER: A. Public interface of Model 1 (fire and smoke detection). Keep predict()'s signature stable.

predict() returns the list of detections (contract in src/contracts.py).
run_detection() returns the same detections plus the metadata the app needs (model version, whether the
weights have a training record, thresholds, geolocation status, warnings).

Honesty rules enforced here:
- A detection in an image is NOT a fire location. geolocation_status is "unknown" unless the image has EXIF GPS,
  and then it is only "approximate": EXIF GPS is the position of the CAMERA, not of the fire.
- Weights without a train_info.json next to them are reported as not validated.
"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.contracts import make_detection
from src.utils.geo import find_territory
from src.utils.provenance import fire_observation, utc_now_iso

ROOT = Path(__file__).resolve().parents[3]
CLASS_NAMES = {0: "smoke", 1: "fire"}
DEFAULT_THRESHOLDS = {"smoke": 0.25, "fire": 0.25}
DEFAULT_WEIGHTS = "models/detection/best.pt"
BOX_COLORS = {"fire": (220, 40, 40), "smoke": (70, 110, 200)}


def _resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() or p.exists() else ROOT / p


def weights_status(weights_path: str = DEFAULT_WEIGHTS) -> dict:
    """validated = a train_info.json sits next to the weights (written by train.py)."""
    p = _resolve(weights_path)
    info_path = p.parent / "train_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    metrics_path = p.parent / "metrics.json"
    return {"path": str(p), "exists": p.exists(), "validated": info is not None, "train_info": info,
            "metrics": json.loads(metrics_path.read_text()) if metrics_path.exists() else None}


def find_weights() -> dict:
    """Official weights (if trained) and development weights found under runs/ (newest first)."""
    official = _resolve(DEFAULT_WEIGHTS)
    dev = sorted((ROOT / "runs").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {"official": str(official) if official.exists() else None, "development": [str(p) for p in dev]}


@lru_cache(maxsize=4)
def _load_model(path: str, mtime: float):
    from ultralytics import YOLO

    return YOLO(path)


def load_model(weights_path: str = DEFAULT_WEIGHTS):
    p = _resolve(weights_path)
    if not p.exists():
        raise FileNotFoundError(f"Weights not found: {p}. Train the model (see train.py) or pass weights_path.")
    return _load_model(str(p), p.stat().st_mtime)


def model_version(weights_path: str = DEFAULT_WEIGHTS) -> str:
    p = _resolve(weights_path)
    return f"yolo11n-{hashlib.sha256(p.read_bytes()).hexdigest()[:8]}"


# ---------------------------------------------------------------- image and EXIF helpers
def _dms_to_deg(dms, ref) -> Optional[float]:
    try:
        d, m, s = (float(x) for x in dms)
        v = d + m / 60.0 + s / 3600.0
        return -v if str(ref).upper() in ("S", "W") else v
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def gps_from_exif_dict(gps_ifd: dict) -> Optional[tuple]:
    """(lat, lon) from an EXIF GPS IFD, or None if missing, invalid or exactly (0, 0)."""
    if not gps_ifd or not all(k in gps_ifd for k in (1, 2, 3, 4)):
        return None
    lat, lon = _dms_to_deg(gps_ifd[2], gps_ifd[1]), _dms_to_deg(gps_ifd[4], gps_ifd[3])
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    return lat, lon


def utc_from_exif(date_original: Optional[str], offset: Optional[str]) -> Optional[str]:
    """UTC ISO time only when EXIF gives BOTH the local time and its UTC offset. Otherwise None (never guess)."""
    if not date_original or not offset:
        return None
    try:
        local = datetime.strptime(date_original.strip(), "%Y:%m:%d %H:%M:%S")
        sign = -1 if offset.strip().startswith("-") else 1
        hh, mm = offset.strip().lstrip("+-").split(":")
        return (local - sign * timedelta(hours=int(hh), minutes=int(mm))).replace(tzinfo=timezone.utc).isoformat()
    except (ValueError, TypeError):
        return None


def load_image(image):
    """Return (RGB PIL image with EXIF orientation applied, exif or None, short image id).

    Accepts a path, a file-like object, a PIL image or a numpy array (BGR, like OpenCV/Ultralytics)."""
    raw = None
    if isinstance(image, (str, Path)):
        raw = Path(image).read_bytes()
        img = Image.open(io.BytesIO(raw))
    elif hasattr(image, "read"):
        raw = image.read()
        img = Image.open(io.BytesIO(raw))
    elif isinstance(image, Image.Image):
        img = image
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")
    try:
        exif = img.getexif()
    except Exception:
        exif = None
    img = ImageOps.exif_transpose(img).convert("RGB")
    digest = hashlib.sha1(raw if raw is not None else img.tobytes()).hexdigest()[:12]
    return img, exif, digest


def _exif_metadata(exif) -> dict:
    out = {"gps": None, "timestamp_utc": None}
    if exif is None:
        return out
    try:
        out["gps"] = gps_from_exif_dict(dict(exif.get_ifd(0x8825)))
        ifd = exif.get_ifd(0x8769)
        out["timestamp_utc"] = utc_from_exif(ifd.get(36867), ifd.get(36881))
    except Exception:
        pass
    return out


def _np(x) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x)


# ---------------------------------------------------------------- inference
def run_detection(image, conf_thresholds: Optional[Dict[str, float]] = None,
                  weights_path: str = DEFAULT_WEIGHTS, imgsz: Optional[int] = None, model=None) -> dict:
    thresholds = dict(DEFAULT_THRESHOLDS)
    for k, v in (conf_thresholds or {}).items():
        if k not in thresholds:
            raise ValueError(f"Unknown class '{k}'. Known classes: {sorted(thresholds)}")
        thresholds[k] = float(v)

    img, exif, image_id = load_image(image)
    width, height = img.size
    meta = _exif_metadata(exif)
    info = getattr(model, "engine_info", None)  # optional engines (e.g. hosted Roboflow) describe themselves
    if model is None:
        status, version = weights_status(weights_path), model_version(weights_path)
    elif info:
        status, version = {"validated": bool(info.get("validated")), "path": info["path"]}, info["version"]
    else:
        status, version = {"validated": False, "path": "injected model"}, "injected-model"
    model = model or load_model(weights_path)

    kwargs = {"conf": min(thresholds.values()), "verbose": False}
    if imgsz:
        kwargs["imgsz"] = imgsz
    result = model.predict(img, **kwargs)[0]
    boxes = result.boxes
    xyxy, conf, cls = _np(boxes.xyxy), _np(boxes.conf), _np(boxes.cls)

    if meta["gps"] is not None:
        lat, lon = meta["gps"]
        geolocation = {"status": "approximate", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                       "territory_id": find_territory(lon, lat),
                       "note": "EXIF GPS is the position of the camera, not of the fire."}
    else:
        geolocation = {"status": "unknown", "geometry": None, "territory_id": None,
                       "note": "No reliable GPS metadata in the image."}

    detections: List[dict] = []
    for box, c, k in zip(xyxy, conf, cls):
        name = CLASS_NAMES[int(k)]
        if float(c) < thresholds[name]:
            continue
        obs = fire_observation("image_upload", geolocation["territory_id"], name, round(float(c), 4),
                               geometry=geolocation["geometry"], geolocation_status=geolocation["status"],
                               timestamp_utc=meta["timestamp_utc"], model_version=version)
        d = make_detection(obs, [round(float(v), 1) for v in box], (width, height))
        d["image_id"] = image_id
        detections.append(d)
    detections.sort(key=lambda d: -d["confidence"])

    warnings = []
    if not status["validated"]:
        warnings.append(info["warning"] if info and info.get("warning") else
                        "Weights have no training record (train_info.json): detections are NOT reliable.")
    if not detections:
        warnings.append("Nothing detected above the thresholds. This does not prove that there is no fire or smoke.")
    return {"image_id": image_id, "image_size": [width, height], "created_utc": utc_now_iso(),
            "model_version": version, "model_validated": status["validated"], "weights_path": status["path"],
            "thresholds": thresholds, "geolocation": geolocation, "exif_timestamp_utc": meta["timestamp_utc"],
            "detections": detections, "warnings": warnings}


def predict(image, conf_thresholds: Optional[Dict[str, float]] = None,
            weights_path: str = DEFAULT_WEIGHTS) -> List[dict]:
    """Run the detector on one image (path, file object, PIL image or BGR numpy array).

    Returns detections built with src.contracts.make_detection(): class in {"fire", "smoke"}, confidence,
    bbox_xyxy, image_size, model_version, geolocation_status ("unknown" unless EXIF GPS, then "approximate")."""
    return run_detection(image, conf_thresholds, weights_path)["detections"]


def draw_detections(image: Image.Image, detections: List[dict]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width = max(2, round(max(out.size) / 300))
    for d in detections:
        color = BOX_COLORS.get(d["class"], (0, 0, 0))
        x1, y1, x2, y2 = d["bbox_xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        label = f"{d['class']} {d['confidence']:.2f}"
        tw = draw.textlength(label)
        draw.rectangle([x1, max(0, y1 - 14), x1 + tw + 6, max(14, y1)], fill=color)
        draw.text((x1 + 3, max(0, y1 - 13)), label, fill=(255, 255, 255))
    return out


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run the detector on one image and save the annotated copy.")
    ap.add_argument("image")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--fire", type=float, default=DEFAULT_THRESHOLDS["fire"])
    ap.add_argument("--smoke", type=float, default=DEFAULT_THRESHOLDS["smoke"])
    ap.add_argument("--out", default="runs/predict_check.jpg")
    a = ap.parse_args()
    result = run_detection(a.image, {"fire": a.fire, "smoke": a.smoke}, a.weights)
    img, _, _ = load_image(a.image)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    draw_detections(img, result["detections"]).save(a.out)
    print(json.dumps({k: v for k, v in result.items() if k != "detections"}, indent=2))
    for d in result["detections"]:
        print(d["class"], d["confidence"], d["bbox_xyxy"])
    print(f"{len(result['detections'])} detection(s), annotated image: {a.out}")


if __name__ == "__main__":
    _cli()
