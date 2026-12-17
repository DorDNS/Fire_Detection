"""OWNER: A. Cached loaders shared by the Streamlit pages. Reads configs/ only, no territory is hard coded."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from src.config.settings import department_territory, load_data_sources, load_territories  # noqa: E402

AVAILABILITY_LABELS = {"verified": "Verified", "partial": "Partial", "unknown": "Not verified yet"}


@st.cache_data
def territories_table() -> pd.DataFrame:
    rows = []
    for t in load_territories().values():
        lon_min, lat_min, lon_max, lat_max = t.bbox_wgs84
        rows.append({
            "ID": t.territory_id, "Territory": t.name, "Type": t.kind, "Projected CRS": t.crs_projected,
            "Longitude range": f"{lon_min} to {lon_max}", "Latitude range": f"{lat_min} to {lat_max}",
        })
    return pd.DataFrame(rows)


@st.cache_data
def availability_table() -> pd.DataFrame:
    """Rows = territories, columns = data layers. 'Not verified yet' is NOT 'no data' and NOT 'no risk'."""
    sources = load_data_sources()["sources"]
    rows = []
    for tid in load_territories():
        row = {"ID": tid}
        for key, src in sources.items():
            status = src.get("availability", {}).get(tid, "unknown")
            row[f"{key} ({src.get('id', key)})"] = AVAILABILITY_LABELS.get(status, status)
        rows.append(row)
    return pd.DataFrame(rows).set_index("ID")


def territory_polygons() -> List[Dict]:
    out = []
    for t in load_territories().values():
        a, b, c, d = t.bbox_wgs84
        out.append({
            "id": t.territory_id, "name": t.name, "crs": t.crs_projected, "kind": t.kind,
            "polygon": [[a, b], [c, b], [c, d], [a, d]], "center": list(t.center_wgs84),
        })
    return out


def zoom_for_bbox(bbox) -> float:
    lon_min, lat_min, lon_max, lat_max = bbox
    span = max(lon_max - lon_min, (lat_max - lat_min) * 1.4)
    return float(max(3.0, min(11.0, math.log2(360.0 / span) - 0.3)))


def model_status() -> List[Dict]:
    """Honest status of each module, read from the files that actually exist."""
    root = ROOT
    detection_info = root / "models" / "detection" / "train_info.json"
    detection = "Not trained yet"
    if (root / "models" / "detection" / "best.pt").exists():
        detection = "Weights available (classes: smoke, fire)"
        if detection_info.exists():
            detection += f", trained {json.loads(detection_info.read_text())['created_utc'][:10]}"
    spread_ready = (root / "src" / "models" / "spread" / "cellular_automaton.py").exists()
    ignition_ready = (root / "src" / "models" / "ignition" / "train.py").exists()
    return [
        {"Module": "Model 1: Fire and smoke detection", "Status": detection},
        {"Module": "Model 2: Fire spread estimation", "Status": "Implemented" if spread_ready else "In progress"},
        {"Module": "Model 3: Ignition susceptibility (extension)", "Status": "Implemented" if ignition_ready else "Not started (optional extension)"},
    ]


DEPARTMENTS_FILE = ROOT / "data" / "reference" / "departements-light.geojson"


def _bbox(coords, acc):
    if isinstance(coords[0], (int, float)):
        acc[0] = min(acc[0], coords[0]); acc[1] = min(acc[1], coords[1])
        acc[2] = max(acc[2], coords[0]); acc[3] = max(acc[3], coords[1])
    else:
        for c in coords:
            _bbox(c, acc)


@st.cache_data
def department_geojson() -> dict:
    """Department outlines (display only) with code, name, territory id and bbox added to each feature."""
    if not DEPARTMENTS_FILE.exists():
        raise FileNotFoundError(f"{DEPARTMENTS_FILE} is missing. Run: python -m src.data.build_reference")
    data = json.loads(DEPARTMENTS_FILE.read_text(encoding="utf-8"))
    for f in data["features"]:
        acc = [180.0, 90.0, -180.0, -90.0]
        _bbox(f["geometry"]["coordinates"], acc)
        p = f["properties"]
        p["territory"] = department_territory(p["code"])
        p["bbox"] = acc
    return data


@st.cache_data
def departments_table() -> pd.DataFrame:
    rows = [{"Code": f["properties"]["code"], "Department": f["properties"]["nom"],
             "Territory": f["properties"]["territory"]} for f in department_geojson()["features"]]
    return pd.DataFrame(rows).sort_values("Code").reset_index(drop=True)


@st.cache_data
def datasets_used() -> dict:
    """Datasets and external assets actually used (configs/datasets_used.yaml)."""
    return yaml.safe_load((ROOT / "configs" / "datasets_used.yaml").read_text())


@st.cache_data
def _read_metrics(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def evaluation_summary():
    """models/detection/metrics.json, or None if no evaluation has been run. Re-read when the file changes."""
    path = ROOT / "models" / "detection" / "metrics.json"
    return _read_metrics(str(path), path.stat().st_mtime) if path.exists() else None
