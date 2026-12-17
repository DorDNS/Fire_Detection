import numpy as np
import pytest
from PIL import Image

from src.models.detection.predict import run_detection
from src.models.detection.roboflow_engine import RoboflowError, RoboflowModel, parse_predictions

RESPONSE = {"image": {"width": 200, "height": 100}, "predictions": [
    {"x": 100, "y": 50, "width": 40, "height": 20, "confidence": 0.9, "class": "fire", "class_id": 0},
    {"x": 50, "y": 40, "width": 20, "height": 20, "confidence": 0.3, "class": "smoke", "class_id": 1},
    {"x": 10, "y": 10, "width": 10, "height": 10, "confidence": 0.1, "class": "fire", "class_id": 0},
]}


def test_parse_converts_centre_boxes_and_uses_our_class_ids():
    xyxy, conf, cls = parse_predictions(RESPONSE)
    assert xyxy[0].tolist() == [80, 40, 120, 60]
    assert cls.tolist() == [1, 0, 1]  # fire=1, smoke=0 whatever class_id Roboflow returns
    assert conf.tolist() == [0.9, 0.3, 0.1]


def test_parse_empty_and_unknown_class():
    xyxy, conf, cls = parse_predictions({"predictions": []})
    assert xyxy.shape == (0, 4) and len(conf) == 0
    with pytest.raises(RoboflowError):
        parse_predictions({"predictions": [{"x": 1, "y": 1, "width": 1, "height": 1, "confidence": 1, "class": "cloud"}]})


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(RoboflowError):
        RoboflowModel()


def test_run_detection_with_roboflow_engine_applies_thresholds_and_warns():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    model = RoboflowModel(infer_fn=lambda image, conf: RESPONSE)
    out = run_detection(img, {"smoke": 0.25, "fire": 0.5}, model=model)
    assert [(d["class"], d["confidence"]) for d in out["detections"]] == [("fire", 0.9), ("smoke", 0.3)]
    assert out["model_version"] == "roboflow-dfire-train-kidwv/1"
    assert out["model_validated"] is False
    assert any("Roboflow" in w for w in out["warnings"])
    assert all(d["geolocation_status"] == "unknown" for d in out["detections"])


class FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code, self._payload, self.text = status, payload or {"predictions": []}, "body"

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def post(self, url, **kw):
        self.calls.append((url, kw))
        return self.response


def test_http_request_keeps_key_out_of_url_and_rescales_boxes():
    import base64
    import io

    payload = {"predictions": [{"x": 512, "y": 288, "width": 100, "height": 50, "confidence": 0.8, "class": "smoke"}]}
    session = FakeSession(FakeResponse(payload=payload))
    model = RoboflowModel(api_key="SECRET", session=session)
    img = Image.fromarray(np.zeros((1080, 1920, 3), dtype=np.uint8))  # larger than MAX_SIDE, so downsized by 1024/1920
    res = model.predict(img, conf=0.2)[0]
    url, kw = session.calls[0]
    assert url == "https://serverless.roboflow.com/dfire-train-kidwv/1" and "SECRET" not in url
    assert kw["params"] == {"confidence": 0.2} and kw["headers"]["Authorization"] == "Bearer SECRET"
    sent = Image.open(io.BytesIO(base64.b64decode(kw["data"])))
    assert max(sent.size) == 1024
    cx = (res.boxes.xyxy[0][0] + res.boxes.xyxy[0][2]) / 2
    assert abs(cx - 512 / (1024 / 1920)) < 1e-6  # back in original pixel coordinates


def test_http_error_never_leaks_key():
    model = RoboflowModel(api_key="SECRET", session=FakeSession(FakeResponse(status=401)))
    with pytest.raises(RoboflowError) as exc:
        model.predict(Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)))
    assert "401" in str(exc.value) and "SECRET" not in str(exc.value)
