import numpy as np
import pytest

from src.models.detection.video import analyse_video, sample_indices, summarise, video_info

cv2 = pytest.importorskip("cv2")


def make_video(path, n=60, fps=10, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i * 4 % 255, dtype=np.uint8))
    w.release()


def test_sample_indices_spacing_and_cap():
    assert sample_indices(100, 10, 1.0, 1000) == list(range(0, 100, 10))
    capped = sample_indices(1000, 10, 1.0, 20)
    assert len(capped) == 20 and capped[0] == 0 and capped[-1] > 800  # whole video covered, not only the start
    assert sample_indices(0, 10, 1.0, 5) == [] and sample_indices(10, 0, 1.0, 5) == []


def test_summarise_confirmation_needs_consecutive_frames():
    def rec(t, *dets):
        return {"time_s": t, "detections": [{"class": c, "confidence": s, "bbox_xyxy": [0, 0, 1, 1]} for c, s in dets]}
    records = [rec(0), rec(1, ("fire", 0.4)), rec(2), rec(3, ("fire", 0.6), ("smoke", 0.3)), rec(4, ("fire", 0.7)), rec(5)]
    s = summarise(records, min_consecutive=2)
    assert s["fire"]["frames_with_detection"] == 3 and s["fire"]["first_detection_s"] == 1
    assert s["fire"]["confirmed"] and s["fire"]["confirmed_from_s"] == 3 and s["fire"]["max_confidence"] == 0.7
    assert not s["smoke"]["confirmed"] and s["smoke"]["longest_run"] == 1
    assert not summarise(records, min_consecutive=4)["fire"]["confirmed"]


def test_analyse_video_with_fake_detector(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p)
    assert video_info(str(p))["n_frames"] == 60
    calls = []

    def detect(frame):
        calls.append(frame.shape)
        hit = len(calls) in (3, 4)
        return {"detections": [{"class": "fire", "confidence": 0.8, "bbox_xyxy": [1, 2, 3, 4]}] if hit else []}

    out = analyse_video(str(p), detect, every_s=1.0, max_frames=10)
    assert [r["frame_index"] for r in out["records"]] == [0, 10, 20, 30, 40, 50]
    assert out["error"] is None and calls[0] == (48, 64, 3)
    assert summarise(out["records"])["fire"]["confirmed_from_s"] == 2.0


def test_analyse_video_keeps_partial_results_on_failure(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p)
    n = {"i": 0}

    def flaky(frame):
        n["i"] += 1
        if n["i"] == 3:
            raise RuntimeError("quota exceeded")
        return {"detections": []}

    out = analyse_video(str(p), flaky, every_s=1.0)
    assert len(out["records"]) == 2 and "quota exceeded" in out["error"]


def test_unreadable_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        video_info(str(bad))


def _records():
    box = {"class": "fire", "confidence": 0.9, "bbox_xyxy": [8.0, 8.0, 40.0, 30.0]}
    return [{"frame_index": 10, "time_s": 1.0, "detections": [box]}, {"frame_index": 40, "time_s": 4.0, "detections": []}]


@pytest.mark.parametrize("encoder", ["auto", None])
def test_render_annotated_video_draws_boxes_only_where_analysed(tmp_path, encoder):
    from src.models.detection.video import render_annotated_video

    src, out = tmp_path / "v.avi", tmp_path / "o.mp4"
    make_video(src, n=60, fps=10, size=(64, 48))
    res = render_annotated_video(str(src), _records(), str(out), hold_s=1.0, max_width=64, ffmpeg_exe=encoder)
    assert res["frames"] == 60 and res["encoder"] in ("ffmpeg-h264", "opencv-mp4v")
    if encoder is None:
        assert res["encoder"] == "opencv-mp4v" and res["browser_playable"] is False
    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    assert len(frames) == 60

    def reddish(f):  # the fire colour (BGR 0x22,0x22,0xD6) on the box edge at x=8 (compressed, so a tolerance)
        b, g, r = (int(v) for v in f[20, 8])
        return r > 150 and b < 110 and g < 110

    assert not reddish(frames[5])  # before the first analysed frame: nothing drawn
    assert reddish(frames[10]) and reddish(frames[15])  # the analysed frame and the held frames
    assert not reddish(frames[25])  # after hold_s: nothing, no stale boxes
    assert not reddish(frames[45])  # the second analysed frame has no detection
