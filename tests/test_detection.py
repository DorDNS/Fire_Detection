import pytest

from src.models.detection.prepare_dataset import assign_groups, clean_label_lines


def test_clean_label_lines_drops_invalid_rows():
    rows = ["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.0 0.0", "2 0.5 0.5 0.1 0.1", "0 1.5 0.5 0.1 0.1", "bad row", ""]
    kept, dropped = clean_label_lines(rows)
    assert kept == ["0 0.5 0.5 0.2 0.2"] and dropped == 4


def test_assign_groups_respects_fractions_and_is_deterministic():
    sizes = [60, 50, 40, 30, 20] + [1] * 400
    f = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = assign_groups(sizes, f, seed=1)
    assert a == assign_groups(sizes, f, seed=1)
    total = sum(sizes)
    for s, frac in f.items():
        got = sum(sz for sz, x in zip(sizes, a) if x == s) / total
        assert got == pytest.approx(frac, abs=0.05)


def test_estimate_total_seconds():
    from src.models.detection.train import estimate_total_seconds

    # 500 images in 100 s on 17,000 train images, 60 s validation, 10 epochs
    assert estimate_total_seconds(100.0, 500, 17000, 60.0, 10) == pytest.approx((100 / 500 * 17000 + 60) * 10)


# ------------------------------------------------------------------ Model 1: predict()
import json  # noqa: E402

import numpy as np  # noqa: E402

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from src.models.detection import predict as P  # noqa: E402


class _FakeResult:
    def __init__(self, rows):
        a = np.array(rows, dtype=float).reshape(-1, 6)
        self.boxes = type("B", (), {"xyxy": a[:, :4], "conf": a[:, 4], "cls": a[:, 5]})()


class _FakeModel:
    def __init__(self, rows):
        self.rows, self.kwargs = rows, None

    def predict(self, img, **kwargs):
        self.kwargs = kwargs
        return [_FakeResult(self.rows)]


def _img(size=(200, 100)):
    return Image.new("RGB", size, (120, 120, 120))


def test_predict_thresholds_per_class_and_contract():
    model = _FakeModel([[10, 10, 60, 50, 0.90, 1], [20, 20, 80, 70, 0.30, 0], [5, 5, 15, 15, 0.20, 1]])
    out = P.run_detection(_img(), {"smoke": 0.5, "fire": 0.25}, model=model)
    assert model.kwargs["conf"] == 0.25  # lowest threshold is sent to the model, per-class filtering after
    assert [d["class"] for d in out["detections"]] == ["fire"]  # smoke 0.30 < 0.5, fire 0.20 < 0.25
    d = out["detections"][0]
    assert d["bbox_xyxy"] == [10.0, 10.0, 60.0, 50.0] and d["image_size"] == [200, 100]
    assert d["source"] == "image_upload" and d["geolocation_status"] == "unknown" and d["geometry"] is None
    assert any("NOT reliable" in w for w in out["warnings"])  # injected model has no training record


def test_predict_nothing_detected_does_not_claim_absence_of_fire():
    out = P.run_detection(_img(), model=_FakeModel([]))
    assert out["detections"] == [] and any("does not prove" in w for w in out["warnings"])


def test_unknown_class_threshold_rejected():
    with pytest.raises(ValueError):
        P.run_detection(_img(), {"flame": 0.5}, model=_FakeModel([]))


def test_class_mapping_matches_dataset():
    from src.models.detection.train import EXPECTED_NAMES

    assert P.CLASS_NAMES == EXPECTED_NAMES == {0: "smoke", 1: "fire"}


def test_exif_gps_is_approximate_camera_position_only():
    gps = {1: "N", 2: (44.0, 50.0, 24.0), 3: "W", 4: (0.0, 34.0, 48.0)}
    lat, lon = P.gps_from_exif_dict(gps)
    assert lat == pytest.approx(44.84) and lon == pytest.approx(-0.58)
    assert P.gps_from_exif_dict({1: "N", 2: (0, 0, 0), 3: "E", 4: (0, 0, 0)}) is None  # (0, 0) is not a position
    assert P.gps_from_exif_dict({}) is None and P.gps_from_exif_dict({1: "N"}) is None


def test_exif_time_requires_offset():
    assert P.utc_from_exif("2026:07:01 14:30:00", "+02:00") == "2026-07-01T12:30:00+00:00"
    assert P.utc_from_exif("2026:07:01 14:30:00", None) is None


def test_weights_status_depends_on_train_info(tmp_path):
    w = tmp_path / "best.pt"
    w.write_bytes(b"x")
    assert P.weights_status(str(w))["validated"] is False
    (tmp_path / "train_info.json").write_text(json.dumps({"created_utc": "2026-12-16T00:00:00+00:00"}))
    assert P.weights_status(str(w))["validated"] is True


def test_missing_weights_raise_clear_error():
    with pytest.raises(FileNotFoundError):
        P.load_model("does/not/exist.pt")


def test_draw_detections_keeps_size_and_does_not_modify_input():
    img = _img()
    before = img.tobytes()
    det = {"class": "fire", "confidence": 0.9, "bbox_xyxy": [10, 10, 50, 50]}
    out = P.draw_detections(img, [det])
    assert out.size == img.size and img.tobytes() == before and out.tobytes() != before


def test_finalize_copies_best_weights_and_counts_epochs(tmp_path, monkeypatch):
    from argparse import Namespace

    from src.models.detection.train import find_last_checkpoint, write_outputs

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs" / "detect" / "runs" / "detection" / "myrun"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(b"weights")
    (run / "weights" / "last.pt").write_bytes(b"last")
    (run / "results.csv").write_text("epoch,loss\n1,2\n2,1.5\n3,1.2\n")
    a = Namespace(data="data/processed/x/dfire.yaml", model="yolo11n.pt", epochs=20, imgsz=416, batch=16, seed=42)
    write_outputs(a, "n/a", find_last_checkpoint("myrun").parent.parent, interrupted=True)
    info = json.loads((tmp_path / "models/detection/train_info.json").read_text())
    assert (tmp_path / "models/detection/best.pt").read_bytes() == b"weights"
    assert info["epochs_completed"] == 3 and info["stopped_early_by_user"] is True
    assert "mAP" not in json.dumps(info)


# ------------------------------------------------------------------ evaluate.py (pure functions)
def test_iou_and_matching_with_class_confusion_fp_and_fn():
    import numpy as np

    from src.models.detection import evaluate as E

    assert E.iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] == pytest.approx(1.0)
    assert E.iou_matrix([[0, 0, 10, 10]], [[20, 20, 30, 30]])[0, 0] == 0.0
    gts = [(0, [0, 0, 10, 10]), (1, [20, 20, 30, 30]), (1, [100, 100, 120, 120])]
    preds = [(0, 0.9, [0, 0, 10, 10]),        # correct smoke
             (0, 0.8, [20, 20, 30, 30]),      # fire predicted as smoke: confusion
             (1, 0.7, [50, 50, 60, 60])]      # nothing there: false positive
    pairs = E.match(gts, preds)
    assert (0, 0, 0.9) in pairs and (1, 0, 0.8) in pairs and (None, 1, 0.7) in pairs and (1, None, None) in pairs
    cm = np.zeros((3, 3), int)
    E.add_to_confusion(cm, pairs)
    # rows = truth (smoke, fire, background), columns = prediction
    assert cm.tolist() == [[1, 0, 0], [1, 0, 1], [0, 1, 0]]
    prf = E.class_prf(cm)
    assert prf["smoke"]["tp"] == 1 and prf["smoke"]["fp"] == 1 and prf["smoke"]["precision"] == 0.5
    assert prf["fire"]["tp"] == 0 and prf["fire"]["fn"] == 2 and prf["fire"]["recall"] == 0.0


def test_evaluate_threshold_image_level_and_thresholds_per_class():
    from src.models.detection import evaluate as E

    box = [0, 0, 10, 10]
    records = [{"gts": [(1, box)], "preds": [(1, 0.6, box)]},        # fire found
               {"gts": [(1, box)], "preds": [(1, 0.2, box)]},        # fire below threshold: missed
               {"gts": [], "preds": [(0, 0.9, box)]},                # smoke false alarm
               {"gts": [], "preds": []}]                             # empty and quiet
    res = E.evaluate_threshold(records, {"smoke": 0.25, "fire": 0.25})
    assert res["image_level"]["fire"] == {**res["image_level"]["fire"], "tp": 1, "fn": 1, "fp": 0, "tn": 2}
    assert res["image_level"]["smoke"]["fp"] == 1
    assert res["image_level"]["any"]["tp"] == 1 and res["image_level"]["any"]["fn"] == 1 and res["image_level"]["any"]["fp"] == 1
    assert res["per_class"]["fire"]["recall"] == 0.5
    low = E.evaluate_threshold(records, {"smoke": 0.25, "fire": 0.1})
    assert low["per_class"]["fire"]["recall"] == 1.0


def test_read_gt_converts_normalised_boxes(tmp_path):
    from src.models.detection import evaluate as E

    f = tmp_path / "a.txt"
    f.write_text("1 0.5 0.5 0.2 0.4\n")
    (c, b), = E.read_gt(f, 200, 100)
    assert c == 1 and b == pytest.approx([80, 30, 120, 70])
