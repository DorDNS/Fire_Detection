"""OWNER: A. Evaluate the trained detector on the held-out TEST split. Writes models/detection/metrics.json.

    python -m src.models.detection.evaluate

Two complementary views, both on the test split that was never used to pick the checkpoint:
1. Ultralytics validation: mAP50, mAP50-95, per-class precision/recall (confidence chosen by Ultralytics).
2. Operating-point analysis at the confidence thresholds the app really uses: IoU 0.5 greedy matching,
   confusion matrix (smoke, fire, background), per-class precision/recall, image-level results, and example
   images of false positives, false negatives and correct detections.
No number is typed by hand: docs/evaluation_results.md is generated from metrics.json.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.models.detection.predict import BOX_COLORS, CLASS_NAMES, DEFAULT_THRESHOLDS, model_version

LABELS = ["smoke", "fire", "background"]
BG = 2
SWEEP = [0.10, 0.25, 0.40, 0.50]
PREDICT_CONF = 0.05  # lowest confidence kept; higher thresholds are applied afterwards


# ------------------------------------------------------------------ pure functions (unit tested)
def iou_matrix(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def read_gt(label_path: Path, width: int, height: int) -> List[Tuple[int, List[float]]]:
    gts = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
            gts.append((c, [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]))
    return gts


def match(gts: Sequence[Tuple[int, Sequence[float]]], preds: Sequence[Tuple[int, float, Sequence[float]]],
          iou_thr: float = 0.5) -> List[Tuple[Optional[int], Optional[int], Optional[float]]]:
    """Greedy matching by decreasing confidence, class-agnostic IoU, each ground truth used once.

    Returns (gt_class, pred_class, confidence): matched pairs, false positives (gt None), misses (pred None)."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][1])
    ious = iou_matrix([p[2] for p in preds], [g[1] for g in gts])
    used, out = set(), []
    for i in order:
        best, best_iou = None, iou_thr
        for j in range(len(gts)):
            if j not in used and ious[i, j] >= best_iou:
                best, best_iou = j, ious[i, j]
        if best is None:
            out.append((None, preds[i][0], preds[i][1]))
        else:
            used.add(best)
            out.append((gts[best][0], preds[i][0], preds[i][1]))
    out += [(g[0], None, None) for j, g in enumerate(gts) if j not in used]
    return out


def add_to_confusion(cm: np.ndarray, pairs) -> None:
    for g, p, _ in pairs:
        cm[BG if g is None else g, BG if p is None else p] += 1


def class_prf(cm: np.ndarray) -> Dict[str, dict]:
    out = {}
    for c in (0, 1):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)  # includes objects of the other class and background
        fn = int(cm[c, :].sum() - tp)  # includes objects given the other class and missed objects
        out[CLASS_NAMES[c]] = {"tp": tp, "fp": fp, "fn": fn,
                               "precision": tp / (tp + fp) if tp + fp else None,
                               "recall": tp / (tp + fn) if tp + fn else None}
    return out


def _ratio(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def filter_preds(preds, thresholds: Dict[str, float]):
    return [p for p in preds if p[1] >= thresholds[CLASS_NAMES[p[0]]]]


def evaluate_threshold(records: List[dict], thresholds: Dict[str, float], iou_thr: float = 0.5) -> dict:
    cm = np.zeros((3, 3), int)
    img = {k: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for k in ("smoke", "fire", "any")}
    per_image = []
    for r in records:
        preds = filter_preds(r["preds"], thresholds)
        pairs = match(r["gts"], preds, iou_thr)
        add_to_confusion(cm, pairs)
        per_image.append(pairs)
        for key, cls in (("smoke", 0), ("fire", 1), ("any", None)):
            g = any(c == cls or cls is None for c, _ in r["gts"])
            p = any(c == cls or cls is None for c, _, _ in preds)
            img[key]["tp" if g and p else "fp" if p else "fn" if g else "tn"] += 1
    for v in img.values():
        v["precision"] = _ratio(v["tp"], v["tp"] + v["fp"])
        v["recall"] = _ratio(v["tp"], v["tp"] + v["fn"])
    return {"thresholds": thresholds, "iou_threshold": iou_thr, "per_class": class_prf(cm),
            "confusion_matrix": {"rows_true": LABELS, "cols_predicted": LABELS, "matrix": cm.tolist()},
            "image_level": img, "_per_image": per_image}


# ------------------------------------------------------------------ examples and report
def draw_example(image: Image.Image, gts, preds, title: str) -> Image.Image:
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    w = max(2, round(max(out.size) / 300))
    for c, b in gts:
        d.rectangle(b, outline=(40, 170, 60), width=w)
    for c, conf, b in preds:
        color = BOX_COLORS[CLASS_NAMES[c]]
        d.rectangle(b, outline=color, width=w)
        d.text((b[0] + 3, max(0, b[1] - 12)), f"{CLASS_NAMES[c]} {conf:.2f}", fill=color)
    d.rectangle([0, 0, out.size[0], 14], fill=(0, 0, 0))
    d.text((3, 1), f"{title} | green = ground truth, red = fire, blue = smoke", fill=(255, 255, 255))
    return out


def save_examples(records, per_image, thresholds, out_dir: Path, n: int, seed: int = 0) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp, fn, ok = [], [], []
    for r, pairs in zip(records, per_image):
        fps = [p for p in pairs if p[0] is None]
        fns = [p for p in pairs if p[1] is None]
        if fps:
            fp.append((max(p[2] for p in fps), r))
        if fns:
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for c, b in r["gts"] if any(x[0] == c and x[1] is None for x in fns)]
            fn.append((max(areas) if areas else 0, r))
        if r["gts"] and not fps and not fns and all(p[0] == p[1] for p in pairs):
            ok.append((0, r))
    random.Random(seed).shuffle(ok)
    groups = {"false_positive": sorted(fp, key=lambda t: -t[0])[:n], "missed_object": sorted(fn, key=lambda t: -t[0])[:n],
              "correct": ok[:max(1, n // 2)]}
    for kind, items in groups.items():
        for i, (_, r) in enumerate(items):
            img = Image.open(r["path"])
            draw_example(img, r["gts"], filter_preds(r["preds"], thresholds), kind).save(out_dir / f"{kind}_{i:02d}_{r['name']}.jpg")
    return {k: len(v) for k, v in groups.items()}


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def write_report(m: dict, path: Path) -> None:
    L = [f"# Evaluation results (generated, do not edit by hand)", "",
         f"Split: **{m['split']}**, {m['n_images']} images. Model `{m['model_version']}`. Generated {m['created_utc'][:19]} UTC.", "",
         "## Ultralytics validation (mAP computed at very low confidence)", "",
         "| Class | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for k, v in {**m["per_class"], "all": m["overall"]}.items():
        L.append(f"| {k} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['mAP50'])} | {fmt(v['mAP50-95'])} |")
    L += ["", "Precision and recall above are taken at the confidence that maximises F1 (chosen by Ultralytics), "
          "not at the thresholds used by the app.", ""]
    for thr, op in m["operating_points"].items():
        tag = " (app default)" if op["thresholds"] == m["default_thresholds"] else ""
        L += [f"## Operating point: confidence >= {thr}{tag}", "", "Box level (IoU 0.5), counts and rates:", "",
              "| Class | TP | FP | FN | Precision | Recall |", "|---|---|---|---|---|---|"]
        for k, v in op["per_class"].items():
            L.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {fmt(v['precision'])} | {fmt(v['recall'])} |")
        cmx = op["confusion_matrix"]
        L += ["", "Confusion matrix (rows = truth, columns = prediction):", "", "| | " + " | ".join(cmx["cols_predicted"]) + " |",
              "|---|---|---|---|"]
        for lab, row in zip(cmx["rows_true"], cmx["matrix"]):
            L.append(f"| {lab} | " + " | ".join(str(x) for x in row) + " |")
        L += ["", "Image level (is there at least one detection of the class in the image?):", "",
              "| Class | TP | FP | FN | TN | Precision | Recall |", "|---|---|---|---|---|---|---|"]
        for k, v in op["image_level"].items():
            L.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['tn']} | {fmt(v['precision'])} | {fmt(v['recall'])} |")
        L.append("")
    L += ["## Limits", ""] + [f"- {x}" for x in m["limitations"]]
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ inference on the test split (needs ultralytics)
def collect_records(model, data_cfg: dict, split: str, imgsz: int, batch: int, device: str, cache: Path, sha: str) -> List[dict]:
    root = Path(data_cfg["path"])
    img_dir = root / data_cfg[split]
    lbl_dir = img_dir.parent / "labels"
    paths = sorted(img_dir.glob("*.jpg"))
    if cache.exists():
        c = json.loads(cache.read_text())
        if c["sha"] == sha and c["imgsz"] == imgsz and c["n"] == len(paths):
            print(f"reusing cached predictions: {cache}")
            return [{"name": r["name"], "path": r["path"], "gts": [(g[0], g[1]) for g in r["gts"]],
                     "preds": [(p[0], p[1], p[2]) for p in r["preds"]]} for r in c["records"]]
    records = []
    # Chunked on purpose: handing the whole list to Ultralytics can end up as one huge batch (MPS out of memory).
    chunk = max(1, batch)
    for start in range(0, len(paths), chunk):
        part = paths[start:start + chunk]
        results = model.predict([str(p) for p in part], conf=PREDICT_CONF, imgsz=imgsz, device=device,
                                verbose=False)
        for p, res in zip(part, results):
            h, w = res.orig_shape
            b = res.boxes
            xyxy, conf, cls = (np.asarray(x.cpu() if hasattr(x, "cpu") else x) for x in (b.xyxy, b.conf, b.cls))
            preds = [(int(c), float(s), [float(v) for v in box]) for box, s, c in zip(xyxy, conf, cls)]
            records.append({"name": p.stem, "path": str(p), "gts": read_gt(lbl_dir / (p.stem + ".txt"), w, h), "preds": preds})
        done = start + len(part)
        if done % 500 < chunk:
            print(f"  predicted {done}/{len(paths)}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"sha": sha, "imgsz": imgsz, "n": len(paths), "records": records}))
    return records


def main() -> None:
    from ultralytics import YOLO

    from src.models.detection.train import pick_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="models/detection/best.pt")
    ap.add_argument("--data", default="data/processed/dfire_small/dfire.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/evaluation")
    ap.add_argument("--examples", type=int, default=12)
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(a.data).read_text())
    device = pick_device(a.device)
    model = YOLO(a.weights)
    sha = model_version(a.weights)

    print("1/3 predicting on the split (conf >= %.2f)" % PREDICT_CONF)
    records = collect_records(model, cfg, a.split, a.imgsz, a.batch, device, out / f"predictions_{a.split}.json", sha)

    print("2/3 operating-point analysis")
    ops, default_per_image = {}, None
    for t in sorted(set(SWEEP + [DEFAULT_THRESHOLDS["fire"]])):
        res = evaluate_threshold(records, {"smoke": t, "fire": t})
        per_image = res.pop("_per_image")
        ops[f"{t:.2f}"] = res
        if abs(t - DEFAULT_THRESHOLDS["fire"]) < 1e-9:
            default_per_image = per_image
    counts = save_examples(records, default_per_image, DEFAULT_THRESHOLDS, out / "examples", a.examples)
    print("examples saved:", counts)

    print("3/3 Ultralytics validation (mAP), this part is slow")
    r = model.val(data=a.data, split=a.split, imgsz=a.imgsz, batch=a.batch, device=device, plots=True,
                  project=str(out), name="val", exist_ok=True)
    box = r.box
    per_class = {CLASS_NAMES[int(ci)]: {"precision": float(box.p[i]), "recall": float(box.r[i]),
                                         "mAP50": float(box.ap50[i]), "mAP50-95": float(box.ap[i])}
                 for i, ci in enumerate(box.ap_class_index)}
    info_path = Path(a.weights).parent / "train_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if "epochs_completed" not in info:  # older train_info.json: count the rows really logged by the training run
        csv_path = Path(info.get("run_dir", "")) / "results.csv"
        if csv_path.exists():
            info["epochs_completed"] = max(0, len(csv_path.read_text().strip().splitlines()) - 1)
    metrics = {
        "split": a.split, "n_images": len(records), "imgsz": a.imgsz, "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": sha, "weights_path": a.weights, "default_thresholds": DEFAULT_THRESHOLDS,
        "overall": {"precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50), "mAP50-95": float(box.map)},
        "per_class": per_class, "operating_points": ops, "example_images_dir": str(out / "examples"),
        "limitations": [
            f"Evaluated on the {a.split} split built by prepare_dataset.py: near-duplicate frames are kept in the same split, "
            "but the grouping is a thumbnail heuristic and some leakage may remain.",
            "D-Fire only: web and surveillance images, not representative of French landscapes or of a given camera.",
            f"Training used a reduced subset (epochs completed: {info.get('epochs_completed', 'unknown')}, image size "
            f"{info.get('imgsz', 'unknown')}); the training curve had not converged, so a longer run could do better.",
            "Operating-point tables use greedy IoU 0.5 matching; mAP uses the Ultralytics protocol. The two are not identical.",
        ],
    }
    Path("models/detection").mkdir(parents=True, exist_ok=True)
    Path("models/detection/metrics.json").write_text(json.dumps(metrics, indent=2))
    Path("docs").mkdir(exist_ok=True)
    write_report(metrics, Path("docs/evaluation_results.md"))
    print("written: models/detection/metrics.json, docs/evaluation_results.md, examples in", out / "examples")


if __name__ == "__main__":
    main()
