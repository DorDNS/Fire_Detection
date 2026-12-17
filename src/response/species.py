"""Animal species RECORDED inside a zone, from the GBIF occurrence search API.

What this is: a list of species that people have observed in the zone, taken from records of datasets published under
CC0 or CC BY. What it is NOT: a count of animals. A record is one observation (often one animal, sometimes a group),
and the density of records follows where observers go, not where animals live. So this says which species are
documented nearby, never how many individuals would be affected."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ENDPOINT = "https://api.gbif.org/v1/occurrence/search"
USER_AGENT = "wildfire-prototype-efrei/0.1 (academic project, cached queries)"
LICENSES = ("CC0_1_0", "CC_BY_4_0")
ANIMALIA_KEY = 1  # GBIF backbone kingdom key of Animalia (records are also filtered on the kingdom name)
PAGE = 300  # maximum page size of the GBIF search API
ROOT = Path(__file__).resolve().parents[2]


class GbifError(RuntimeError):
    pass


def hull_wkt(grid, mask: np.ndarray) -> Optional[str]:
    """Convex hull of the affected cells as a counter-clockwise WKT polygon in WGS84 (the order GBIF requires)."""
    from shapely.geometry import MultiPoint, box
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union

    from src.utils.geo import to_wgs84

    rows, cols = np.where(mask)
    if len(rows) == 0:
        return None
    cs = grid.cell_size_m
    geom = unary_union([box(grid.x_min + c * cs, grid.y_max - (r + 1) * cs, grid.x_min + (c + 1) * cs,
                            grid.y_max - r * cs) for r, c in zip(rows, cols)]).convex_hull
    ring = [to_wgs84(x, y, grid.territory_id) for x, y in geom.exterior.coords]
    poly = orient(MultiPoint(ring).convex_hull, sign=1.0)
    return "POLYGON((" + ",".join(f"{x:.5f} {y:.5f}" for x, y in poly.exterior.coords) + "))"


def fetch_records(wkt: str, max_pages: int = 5, session=None, cache_dir: Optional[str] = None) -> dict:
    """Animal records inside the polygon, up to max_pages * 300. Returns {records, total, truncated}."""
    key = hashlib.sha1(f"{wkt}|{max_pages}|{LICENSES}".encode()).hexdigest()[:12]
    cache = (Path(cache_dir) if cache_dir else ROOT / "data" / "interim") / f"gbif_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if session is None:
        import requests

        session = requests
    records, total = [], 0
    for page in range(max_pages):
        params = {"geometry": wkt, "hasCoordinate": "true", "hasGeospatialIssue": "false", "kingdomKey": ANIMALIA_KEY,
                  "license": list(LICENSES), "limit": PAGE, "offset": page * PAGE}
        try:
            r = session.get(ENDPOINT, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
        except Exception as exc:
            raise GbifError(f"Could not reach GBIF: {type(exc).__name__}: {str(exc)[:150]}") from exc
        if r.status_code != 200:
            raise GbifError(f"GBIF answered HTTP {r.status_code}.")
        try:
            body = r.json()
        except ValueError:
            raise GbifError("GBIF answered with something that is not JSON.")
        total = int(body.get("count", 0))
        records.extend({"species": x.get("species") or x.get("scientificName"), "class": x.get("class") or "Unknown",
                        "kingdom": x.get("kingdom")} for x in body.get("results", []))
        if body.get("endOfRecords", True):
            break
    out = {"records": records, "total": total, "truncated": total > len(records)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def summarise(data: dict, top: int = 10) -> dict:
    """Species recorded, by class and the most recorded ones. Only Animalia records with a species name count."""
    recs = [r for r in data["records"] if r.get("species") and (r.get("kingdom") in (None, "Animalia"))]
    per_species = Counter(r["species"] for r in recs)
    classes = defaultdict(set)
    for r in recs:
        classes[r["class"]].add(r["species"])
    return {"records": len(recs), "species": len(per_species), "truncated": data["truncated"], "total": data["total"],
            "by_class": dict(sorted(((c, len(s)) for c, s in classes.items()), key=lambda kv: -kv[1])),
            "top_species": [{"species": s, "records": n, "class": next(r["class"] for r in recs if r["species"] == s)}
                            for s, n in per_species.most_common(top)]}
