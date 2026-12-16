"""OWNER: A. Build a leakage-free YOLO dataset from the raw D-Fire download.

Why: the official D-Fire train/test folders contain many near-duplicate frames (video frames).
Measured on a sample: ~74% of AoF test images have a near-duplicate in train. Metrics computed on
that test set would be optimistic. This script groups near-duplicates (24x24 grayscale thumbnails,
RMS distance) and assigns WHOLE groups to train / val / test.

Raw data is never modified. Output goes to data/processed/dfire_yolo/ (hard links, or copies).

Usage:
    python -m src.models.detection.prepare_dataset --dry-run        # stats only, writes nothing
    python -m src.models.detection.prepare_dataset                  # build the dataset
Class ids (deduced from the official counts, 14,692 fire / 11,865 smoke boxes): 0 = smoke, 1 = fire.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

CLASS_NAMES = {0: "smoke", 1: "fire"}
THUMB = 24


def clean_label_lines(lines: Sequence[str]) -> Tuple[List[str], int]:
    """Keep valid YOLO rows only. Returns (kept rows, number of dropped rows)."""
    kept, dropped = [], 0
    for line in lines:
        p = line.split()
        if not p:
            continue
        try:
            ok = len(p) == 5 and int(p[0]) in CLASS_NAMES
            if ok:
                x, y, w, h = map(float, p[1:])
                ok = 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        except ValueError:
            ok = False
        if ok:
            kept.append(" ".join(p))
        else:
            dropped += 1
    return kept, dropped


def assign_groups(group_sizes: Sequence[int], fractions: Dict[str, float], seed: int) -> List[str]:
    """Assign each group to a split so that split sizes follow `fractions`.

    Largest groups first (random tie-break), each goes to the split with the biggest relative deficit.
    Returns one split name per group, in the order of group_sizes.
    """
    rng = random.Random(seed)
    order = sorted(range(len(group_sizes)), key=lambda i: (-group_sizes[i], rng.random()))
    total = float(sum(group_sizes))
    current = {s: 0 for s in fractions}
    out = [""] * len(group_sizes)
    for i in order:
        deficit = {s: (fractions[s] * total - current[s]) / (fractions[s] * total) for s in fractions}
        best = max(deficit, key=lambda s: (deficit[s], rng.random()))
        out[i] = best
        current[best] += group_sizes[i]
    return out


def _thumb(path: Path) -> np.ndarray:
    from PIL import Image

    im = Image.open(path)
    im.draft("L", (64, 64))
    return np.asarray(im.convert("L").resize((THUMB, THUMB)), dtype=np.float32).ravel()


def compute_thumbnails(paths: Sequence[Path], cache: Path) -> np.ndarray:
    keys = np.array([str(p) for p in paths])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if z["keys"].shape == keys.shape and (z["keys"] == keys).all():
            return z["thumbs"]
    thumbs = np.stack([_thumb(p) for p in paths])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, keys=keys, thumbs=thumbs)
    return thumbs


def near_duplicate_groups(thumbs: np.ndarray, rms_threshold: float, chunk: int = 1500) -> np.ndarray:
    """Connected components of the graph 'RMS pixel distance < threshold'. Returns a group id per image."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n, d = thumbs.shape
    sq = (thumbs ** 2).sum(1)
    limit = rms_threshold ** 2 * d
    rows, cols = [], []
    for s in range(0, n, chunk):
        block = thumbs[s:s + chunk]
        d2 = sq[s:s + chunk, None] + sq[None, :] - 2.0 * block @ thumbs.T
        r, c = np.nonzero(d2 < limit)
        rows.append(r + s)
        cols.append(c)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels


def collect_records(raw: Path, limit: int, seed: int) -> List[dict]:
    records = []
    for origin in ("train", "test"):
        img_dir, lbl_dir = raw / origin / "images", raw / origin / "labels"
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue
            raw_rows = [l for l in lbl.read_text().splitlines() if l.strip()]
            kept, dropped = clean_label_lines(raw_rows)
            records.append({"uid": f"{origin}_{img.stem}", "origin": origin, "src": img,
                            "rows": kept, "dropped": dropped, "had_rows": len(raw_rows) > 0})
    if limit:
        random.Random(seed).shuffle(records)
        records = sorted(records[:limit], key=lambda r: r["uid"])
    return records


def place(src: Path, dst: Path, mode: str) -> None:
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/dfire")
    ap.add_argument("--out", default="data/processed/dfire_yolo")
    ap.add_argument("--cache", default="data/interim/dfire_thumbs.npz")
    ap.add_argument("--rms-threshold", type=float, default=4.0, help="near-duplicate threshold (pixel RMS, 0-255)")
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["link", "copy"], default="link")
    ap.add_argument("--limit", type=int, default=0, help="use only N random images (quick test)")
    ap.add_argument("--max-per-group", type=int, default=0,
                    help="TRAIN only: keep at most K images per near-duplicate group (0 = keep all)")
    ap.add_argument("--train-max", type=int, default=0,
                    help="TRAIN only: random cap on the number of training images (0 = keep all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="delete the output folder first")
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    records = collect_records(raw, a.limit, a.seed)
    excluded = [r for r in records if r["had_rows"] and not r["rows"]]
    records = [r for r in records if not (r["had_rows"] and not r["rows"])]
    print(f"images read: {len(records) + len(excluded)} | excluded (all boxes invalid): {len(excluded)} | "
          f"invalid rows dropped: {sum(r['dropped'] for r in records)}")

    cache = Path(a.cache) if not a.limit else Path(a.cache).with_name(f"dfire_thumbs_limit{a.limit}.npz")
    thumbs = compute_thumbnails([r["src"] for r in records], cache)
    groups = near_duplicate_groups(thumbs, a.rms_threshold)
    sizes = Counter(groups.tolist())
    gids = sorted(sizes)
    largest = max(sizes.values())
    print(f"near-duplicate groups: {len(gids)} | largest group: {largest} images "
          f"({100 * largest / len(records):.1f}% of the data) | singletons: {sum(1 for g in gids if sizes[g] == 1)}")
    if largest > 0.15 * len(records):
        print("WARNING: one group holds >15% of the data; lower --rms-threshold to split it.")

    fractions = {"train": 1 - a.val - a.test, "val": a.val, "test": a.test}
    split_of_group = dict(zip(gids, assign_groups([sizes[g] for g in gids], fractions, a.seed)))
    for r, g in zip(records, groups.tolist()):
        r["group"], r["split"] = g, split_of_group[g]

    if a.max_per_group or a.train_max:
        rng = random.Random(a.seed)
        train = [r for r in records if r["split"] == "train"]
        n_before = len(train)
        if a.max_per_group:
            by_group = defaultdict(list)
            for r in train:
                by_group[r["group"]].append(r)
            train = []
            for _, rs in sorted(by_group.items()):
                rng.shuffle(rs)
                train += rs[:a.max_per_group]
        if a.train_max and len(train) > a.train_max:
            rng.shuffle(train)
            train = train[:a.train_max]
        keep = {r["uid"] for r in train}
        records = [r for r in records if r["split"] != "train" or r["uid"] in keep]
        print(f"train subsampled: {n_before} -> {len(train)} images (val and test untouched)")

    stats = {}
    for s in fractions:
        rs = [r for r in records if r["split"] == s]
        boxes = Counter(int(row.split()[0]) for r in rs for row in r["rows"])
        stats[s] = {"images": len(rs), "negatives": sum(1 for r in rs if not r["rows"]),
                    "boxes_smoke": boxes[0], "boxes_fire": boxes[1],
                    "from_official_test": sum(1 for r in rs if r["origin"] == "test")}
        print(f"{s:5s} {stats[s]}")

    if a.dry_run:
        print("dry run: nothing written")
        return

    if out.exists():
        if not a.force:
            raise SystemExit(f"{out} exists. Use --force to rebuild it.")
        shutil.rmtree(out)
    for s in fractions:
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
    with open(out / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "official_origin", "split", "group"])
        for r in records:
            d = out / r["split"]
            place(r["src"], d / "images" / (r["uid"] + ".jpg"), a.mode)
            (d / "labels" / (r["uid"] + ".txt")).write_text("\n".join(r["rows"]) + ("\n" if r["rows"] else ""))
            w.writerow([r["uid"], r["origin"], r["split"], r["group"]])

    (out / "dfire.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        "names:\n  0: smoke\n  1: fire\n")
    (out / "manifest.json").write_text(json.dumps({
        "source": "D-Fire (gaiasd/DFireDataset), raw data untouched",
        "classes": CLASS_NAMES, "rms_threshold": a.rms_threshold, "seed": a.seed,
        "fractions": fractions, "stats": stats, "excluded_images_all_boxes_invalid": [r["uid"] for r in excluded],
        "n_groups": len(gids), "largest_group": largest,
        "max_per_group": a.max_per_group, "train_max": a.train_max}, indent=2))
    print(f"done: {out}/dfire.yaml")


if __name__ == "__main__":
    main()
