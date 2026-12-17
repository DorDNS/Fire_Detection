"""OWNER: A. Build the light department outline used by the app (about 10x smaller than the source).

    python -m src.data.build_reference
Source file stays untouched. Simplification tolerance 0.002 degrees (about 200 m): good for a map
outline, NOT for any area, distance or intersection computation (use the source file for those).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SRC = Path("data/reference/departements-avec-outre-mer.geojson")
DST = Path("data/reference/departements-light.geojson")


def _round(coords, nd=4):
    if isinstance(coords[0], (int, float)):
        return [round(coords[0], nd), round(coords[1], nd)]
    return [_round(c, nd) for c in coords]


def build_light(src: Path = SRC, dst: Path = DST, tolerance_deg: float = 0.002) -> dict:
    from shapely.geometry import mapping, shape

    data = json.loads(src.read_text(encoding="utf-8"))
    for f in data["features"]:
        geom = shape(f["geometry"]).simplify(tolerance_deg, preserve_topology=True)
        m = mapping(geom)
        f["geometry"] = {"type": m["type"], "coordinates": _round(json.loads(json.dumps(m["coordinates"])))}
    dst.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return {"features": len(data["features"]), "src_kb": src.stat().st_size // 1024, "dst_kb": dst.stat().st_size // 1024}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerance", type=float, default=0.002)
    print(build_light(tolerance_deg=ap.parse_args().tolerance))
