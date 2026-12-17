"""Optional second detection engine: a hosted Roboflow model (dfire-train-kidwv/1).

It is NOT our model. The weights cannot be downloaded, the training images and the evaluation protocol behind the
published metrics are unknown, and every image is sent to a third party. Use it as a comparison engine only.
The official engine of the project stays models/detection/best.pt.

The API key is read from the ROBOFLOW_API_KEY environment variable and is never written to any file.

    export ROBOFLOW_API_KEY=...   # in your shell, never in Git
    python -m src.models.detection.roboflow_engine path/to/image.jpg --out annotated.jpg
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from types import SimpleNamespace
from typing import Callable, List, Optional

import numpy as np
from PIL import Image

MODEL_ID = "dfire-train-kidwv/1"
API_URL = "https://serverless.roboflow.com"
ENV_KEY = "ROBOFLOW_API_KEY"
MAX_SIDE = 1024  # same client side downsizing as the official SDK; boxes are scaled back
TIMEOUT_S = 60
CLASS_IDS = {"smoke": 0, "fire": 1}  # same ids as predict.CLASS_NAMES

WARNING = ("Hosted Roboflow model: weights unavailable, training data and evaluation protocol unknown, "
           "image sent to a third party. Comparison only, not the project's validated model.")


class RoboflowError(RuntimeError):
    pass


def parse_predictions(response: dict, scale: float = 1.0) -> tuple:
    """Roboflow returns centre based boxes (x, y, width, height) in pixels. Convert them to xyxy arrays."""
    boxes, confs, clss = [], [], []
    for p in response.get("predictions", []):
        name = str(p.get("class", "")).lower()
        if name not in CLASS_IDS:
            raise RoboflowError(f"Unexpected class '{p.get('class')}' returned by the model. Known: {sorted(CLASS_IDS)}")
        x, y, w, h = (float(p[k]) / scale for k in ("x", "y", "width", "height"))
        boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        confs.append(float(p["confidence"]))
        clss.append(CLASS_IDS[name])
    return (np.array(boxes, dtype=float).reshape(-1, 4), np.array(confs, dtype=float), np.array(clss, dtype=float))


class RoboflowModel:
    """Looks like an Ultralytics model for run_detection(): predict(img, conf=..., verbose=...) -> [result]."""

    def __init__(self, model_id: str = MODEL_ID, api_key: Optional[str] = None, infer_fn: Optional[Callable] = None,
                 session=None):
        self.model_id = model_id
        self.engine_info = {"version": f"roboflow-{model_id}", "validated": False,
                            "path": f"roboflow:{model_id}", "warning": WARNING}
        self._api_key = api_key or os.environ.get(ENV_KEY)
        self._infer_fn = infer_fn
        self._session = session
        if self._infer_fn is None and not self._api_key:
            raise RoboflowError(f"No API key. Set the {ENV_KEY} environment variable (never put the key in a file).")

    def _post(self, image: Image.Image, conf: float) -> tuple:
        """Same request as the official SDK (API v0): base64 JPEG as body, confidence in the query string,
        the key ONLY in the Authorization header. Returns (json, scale applied to the image)."""
        if self._session is None:
            import requests  # only needed for the real call

            self._session = requests
        img = image.convert("RGB")
        scale = min(1.0, MAX_SIDE / max(img.size))
        if scale < 1.0:
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        body = base64.b64encode(buf.getvalue()).decode("ascii")
        resp = self._session.post(
            f"{API_URL}/{self.model_id}", params={"confidence": conf}, data=body, timeout=TIMEOUT_S,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"})
        if resp.status_code != 200:
            raise RoboflowError(f"Roboflow API answered HTTP {resp.status_code}: {str(resp.text)[:300]}")
        return resp.json(), scale

    def predict(self, image, conf: float = 0.25, verbose: bool = False, **_ignored) -> List[SimpleNamespace]:
        if self._infer_fn is not None:
            response, scale = self._infer_fn(image, conf), 1.0
        else:
            response, scale = self._post(image, conf)
        xyxy, confs, clss = parse_predictions(response, scale)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=confs, cls=clss))]


def _cli() -> None:
    from src.models.detection.predict import draw_detections, load_image, run_detection

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--conf", type=float, default=None, help="same threshold for smoke and fire")
    ap.add_argument("--out", default=None, help="save the annotated image here")
    a = ap.parse_args()
    thr = {"smoke": a.conf, "fire": a.conf} if a.conf is not None else None
    result = run_detection(a.image, thr, model=RoboflowModel())
    print(json.dumps(result, indent=2, default=str))
    if a.out:
        img, _, _ = load_image(a.image)
        draw_detections(img, result["detections"]).save(a.out)
        print(f"annotated image: {a.out}")


if __name__ == "__main__":
    _cli()
