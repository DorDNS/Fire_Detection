"""OWNER: A. Public interface of Model 1. Keep this signature stable."""
from __future__ import annotations

from typing import Dict, List, Optional


def predict(image, conf_thresholds: Optional[Dict[str, float]] = None,
            weights_path: str = "models/detection/best.pt") -> List[dict]:
    """Run the detector on one image (path, PIL image or numpy array).

    Returns a list of detections built with src.contracts.make_detection():
    class in {"fire", "smoke"}, confidence, bbox_xyxy, image_size, model_version,
    geolocation_status = "unknown" unless reliable EXIF GPS exists.
    Classes that were not validated must be reported by the caller, never hidden.
    """
    raise NotImplementedError("A: implement with Ultralytics YOLO11n")
