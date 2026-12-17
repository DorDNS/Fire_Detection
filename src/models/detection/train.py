"""OWNER: A. Train YOLO11n on the leakage-free D-Fire dataset (classes: 0 smoke, 1 fire).

Step 0, build a reduced training set (see prepare_dataset.py):
    python -m src.models.detection.prepare_dataset --max-per-group 2 --train-max 6000 \
        --out data/processed/dfire_small --force
Step 1, measure speed on a RANDOM sample with mosaic ON (about 3-5 minutes):
    python -m src.models.detection.train --data data/processed/dfire_small/dfire.yaml --speed-test
Step 2, real training (keep the Mac plugged in and awake: caffeinate -i python -m ...):
    python -m src.models.detection.train --data data/processed/dfire_small/dfire.yaml
Stop early with Ctrl+C, then keep the best weights so far:
    python -m src.models.detection.train --finalize
Resume after an interruption:
    python -m src.models.detection.train --data data/processed/dfire_small/dfire.yaml --resume

The best weights are copied to models/detection/best.pt with a train_info.json.
No metric is written by hand: metrics come from evaluate.py on the held-out test split.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

EXPECTED_NAMES = {0: "smoke", 1: "fire"}
PROJECT = Path("runs/detection").resolve()


def estimate_total_seconds(train_s_small: float, n_used: int, n_train: int, val_s: float, epochs: int) -> float:
    """Extrapolate total training time from a small timed run (rough: ignores warm-up and caching)."""
    return ((train_s_small / n_used) * n_train + val_s) * epochs


def check_dataset(data_yaml: Path):
    cfg = yaml.safe_load(data_yaml.read_text())
    names = {int(k): v for k, v in cfg["names"].items()}
    if names != EXPECTED_NAMES:
        raise SystemExit(f"Unexpected class names {names}, expected {EXPECTED_NAMES}")
    train_dir = Path(cfg["path"]) / cfg["train"]
    images = sorted(train_dir.glob("*.jpg"))
    if not images:
        raise SystemExit("No training images found. Run prepare_dataset first.")
    return images, cfg


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")


def find_last_checkpoint(name: str) -> Path:
    found = sorted(Path("runs").glob(f"**/{name}/weights/last.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"No checkpoint found for run '{name}' under runs/")
    return found[-1]


def speed_test(a, images, cfg, device: str) -> None:
    """Random sample, mosaic ON, 2-class model for validation timing."""
    from ultralytics import YOLO

    n_used = min(a.speed_images, len(images))
    sample = random.Random(a.seed).sample(images, n_used)
    PROJECT.mkdir(parents=True, exist_ok=True)
    list_file = PROJECT / "speedtest_train.txt"
    list_file.write_text("\n".join(str(p.resolve()) for p in sample))
    tmp_yaml = PROJECT / "speedtest.yaml"
    tmp_yaml.write_text(yaml.safe_dump({"path": cfg["path"], "train": str(list_file), "val": cfg["val"],
                                        "names": cfg["names"]}))
    marks = {}
    model = YOLO(a.model)
    model.add_callback("on_train_epoch_start", lambda tr: marks.__setitem__("start", time.time()))
    model.add_callback("on_train_epoch_end", lambda tr: marks.__setitem__("end", time.time()))
    model.train(data=str(tmp_yaml), epochs=1, close_mosaic=0, imgsz=a.imgsz, batch=a.batch, device=device,
                workers=a.workers, cache=a.cache, project=str(PROJECT), name="speedtest", exist_ok=True,
                plots=False, seed=a.seed)
    train_s = marks["end"] - marks["start"]
    save_dir = Path(model.trainer.save_dir)
    t0 = time.time()
    YOLO(str(save_dir / "weights" / "best.pt")).val(data=a.data, split="val", imgsz=a.imgsz, batch=a.batch,
                                                    device=device, plots=False)
    val_s = time.time() - t0
    n_train = len(images)
    total = estimate_total_seconds(train_s, n_used, n_train, val_s, a.epochs)
    print("\n=== SPEED TEST (rough estimate) ===")
    print(f"device={device} imgsz={a.imgsz} batch={a.batch} cache={a.cache} | mosaic on | {n_used} random images")
    print(f"train: {train_s:.0f}s for {n_used} images -> ~{train_s / n_used * n_train / 60:.1f} min per epoch on {n_train} images")
    print(f"validation of the full val split: {val_s:.0f}s (early model, so a bit pessimistic)")
    print(f"estimated total for {a.epochs} epochs: ~{total / 3600:.1f} h")


def train(a, device: str) -> None:
    import ultralytics
    from ultralytics import YOLO

    if a.resume:
        model = YOLO(str(find_last_checkpoint(a.name)))
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
                    workers=a.workers, cache=a.cache, patience=a.patience, project=str(PROJECT),
                    name=a.name, exist_ok=True, seed=a.seed)
    write_outputs(a, device, Path(model.trainer.save_dir))


def write_outputs(a, device: str, save_dir: Path, interrupted: bool = False) -> None:
    """Copy best.pt to models/detection/ and write train_info.json (no metric is stored by hand)."""
    try:
        import ultralytics

        uv = ultralytics.__version__
    except ImportError:
        uv = "unknown"
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"{best} not found")
    dest = Path("models/detection")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest / "best.pt")
    results = save_dir / "results.csv"
    epochs_done = max(0, sum(1 for _ in open(results)) - 1) if results.exists() else None
    manifest = Path(a.data).parent / "manifest.json"
    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": a.model, "epochs_requested": a.epochs, "epochs_completed": epochs_done,
        "stopped_early_by_user": interrupted, "imgsz": a.imgsz, "batch": a.batch,
        "device": device, "seed": a.seed, "ultralytics_version": uv,
        "classes": EXPECTED_NAMES, "run_dir": str(save_dir),
        "dataset_manifest": json.loads(manifest.read_text()) if manifest.exists() else None,
        "note": "Metrics are NOT stored here: run evaluate.py on the test split.",
    }
    (dest / "train_info.json").write_text(json.dumps(info, indent=2))
    print(f"best weights copied to {dest / 'best.pt'} (from {best}), epochs completed: {epochs_done}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/dfire_small/dfire.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained start weights (downloaded automatically)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4, help="ignored by Ultralytics on MPS (forced to 0)")
    ap.add_argument("--cache", default="ram", choices=["ram", "disk", "False"],
                    help="ram avoids re-decoding JPEGs (3 GB for 6000 images at 416 px)")
    ap.add_argument("--patience", type=int, default=8, help="early stopping on validation fitness")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="yolo11n_dfire")
    ap.add_argument("--speed-test", action="store_true")
    ap.add_argument("--speed-images", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--finalize", action="store_true",
                    help="after a manual stop (Ctrl+C): copy the best weights found so far to models/detection/")
    a = ap.parse_args()
    if a.cache == "False":
        a.cache = False

    if a.finalize:
        write_outputs(a, "n/a", find_last_checkpoint(a.name).parent.parent, interrupted=True)
        return
    images, cfg = check_dataset(Path(a.data))
    device = pick_device(a.device)
    print(f"train images: {len(images)} | device: {device}")
    if a.speed_test:
        speed_test(a, images, cfg, device)
    else:
        train(a, device)


if __name__ == "__main__":
    main()
