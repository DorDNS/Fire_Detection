"""One Overpass request for fire stations, surveillance cameras and roads around a point, with a local cache.

Licence of the data: OpenStreetMap contributors, ODbL (credit and licence mention required).
Usage policy: the public Overpass instance is meant for the OSM community and discourages apps that only consume OSM
data. So this module sends ONE query per zone, identifies itself, caches the answer in data/interim/ (ignored by Git),
tries a second server if the first fails, and can use your own instance through OVERPASS_URL (comma separated list)."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from src.response.geo import bbox_area_km2

ENDPOINT = "https://overpass-api.de/api/interpreter"
# Public instances listed on the OSM wiki Overpass page (read 2026-12-16), no API key needed. Their availability and
# speed are not verified from here. The VK path is given on the wiki without "interpreter": that suffix is assumed.
FALLBACKS = ("https://overpass.private.coffee/api/interpreter",
             "https://ovp.dresel.systems/api/interpreter",
             "https://maps.vk.com/osm/tools/overpass/api/interpreter")
USER_AGENT = "wildfire-prototype-efrei/0.1 (academic project, cached queries)"
ROAD_CLASSES = ("motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|"
                "tertiary_link|unclassified|residential")
MAX_AREA_KM2 = 900.0  # roads
MAX_POINTS_AREA_KM2 = 7000.0  # stations and cameras only
SOURCE = "OpenStreetMap contributors (ODbL), via the Overpass API"
ROOT = Path(__file__).resolve().parents[2]
BUSY = (429, 500, 502, 503, 504)


class OverpassError(RuntimeError):
    pass


def _box(bbox: Sequence[float]) -> str:
    s, w, n, e = bbox
    return f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"


def points_query(bbox: Sequence[float], timeout_s: int = 90) -> str:
    """Fire stations (nodes and ways, with a centre) and surveillance cameras: a light query."""
    b = _box(bbox)
    return (f"[out:json][timeout:{timeout_s}];"
            f"(node[\"amenity\"=\"fire_station\"]{b};way[\"amenity\"=\"fire_station\"]{b};);out center tags;"
            f"node[\"man_made\"=\"surveillance\"]{b};out;")


def roads_query(bbox: Sequence[float], timeout_s: int = 120) -> str:
    """Drivable roads with their geometry and node ids: the heavy query."""
    return (f"[out:json][timeout:{timeout_s}];"
            f"way[\"highway\"~\"^({ROAD_CLASSES})$\"]{_box(bbox)};out geom qt;")


def parse(data: dict) -> dict:
    """Overpass JSON -> stations, cameras, road ways (each with node ids, geometry, tags)."""
    stations, cameras, roads = [], [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {}) or {}
        if tags.get("amenity") == "fire_station":
            pos = el if "lat" in el else el.get("center")
            if pos:
                stations.append({"name": tags.get("name") or tags.get("operator") or "Fire station (unnamed)",
                                 "lat": float(pos["lat"]), "lon": float(pos["lon"]), "osm_id": el.get("id")})
        elif el.get("type") == "node" and tags.get("man_made") == "surveillance":
            cameras.append({"lat": float(el["lat"]), "lon": float(el["lon"]),
                            "kind": tags.get("surveillance") or tags.get("surveillance:type") or "unknown",
                            "camera_type": tags.get("camera:type") or "unknown"})
        elif el.get("type") == "way" and "highway" in tags and el.get("geometry"):
            nodes = el.get("nodes") or []
            geom = el["geometry"]
            if len(nodes) == len(geom) and len(nodes) >= 2:
                roads.append({"highway": tags["highway"], "maxspeed": tags.get("maxspeed"), "nodes": nodes,
                              "lats": [p["lat"] for p in geom], "lons": [p["lon"] for p in geom]})
    return {"stations": stations, "cameras": cameras, "roads": roads,
            "osm_timestamp": (data.get("osm3s") or {}).get("timestamp_osm_base")}


def _get(query: str, cache_dir: Optional[str], session, force: bool) -> dict:
    """POST the query to the first server that answers with valid JSON, with a disk cache. Returns the payload."""
    cache_root = Path(cache_dir) if cache_dir else ROOT / "data" / "interim"
    path = cache_root / f"response_{hashlib.sha1(query.encode()).hexdigest()[:12]}.json"
    if path.exists() and not force:
        payload = json.loads(path.read_text())
        payload["from_cache"] = True
        return payload
    if session is None:
        import requests

        session = requests
    env = os.environ.get("OVERPASS_URL")
    urls = [u.strip() for u in env.split(",") if u.strip()] if env else [ENDPOINT] + list(FALLBACKS)
    errors = []  # type: List[str]
    for url in urls:
        try:
            r = session.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=180)
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {str(exc)[:150]}")
            continue
        if r.status_code in BUSY:
            errors.append(f"{url}: busy (HTTP {r.status_code})")
            continue
        if r.status_code != 200:
            errors.append(f"{url}: HTTP {r.status_code}")
            continue
        try:
            body = r.json()
        except ValueError:
            errors.append(f"{url}: HTTP 200 but not JSON ({str(getattr(r, 'text', ''))[:120]!r})")
            continue
        remark = str(body.get("remark", "")) if isinstance(body, dict) else ""
        if "runtime error" in remark.lower() or "timed out" in remark.lower():
            errors.append(f"{url}: server error ({remark[:120]})")
            continue
        payload = {"fetched_utc": datetime.now(timezone.utc).isoformat(), "response": body, "from_cache": False}
        cache_root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: v for k, v in payload.items() if k != "from_cache"}))
        return payload
    raise OverpassError("Could not get data from any Overpass server. " + " | ".join(errors))


def _wrap(payload: dict, bbox: Sequence[float]) -> dict:
    out = parse(payload["response"])
    out.update({"fetched_utc": payload["fetched_utc"], "from_cache": bool(payload.get("from_cache")),
                "bbox": list(bbox), "source": SOURCE})
    return out


def fetch_points(bbox: Sequence[float], cache_dir: Optional[str] = None, session=None, force: bool = False) -> dict:
    if bbox_area_km2(bbox) > MAX_POINTS_AREA_KM2:
        raise OverpassError(f"The zone covers about {bbox_area_km2(bbox):.0f} km2, the limit is "
                            f"{MAX_POINTS_AREA_KM2:.0f} km2.")
    return _wrap(_get(points_query(bbox), cache_dir, session, force), bbox)


def fetch_roads(bbox: Sequence[float], cache_dir: Optional[str] = None, session=None, force: bool = False) -> dict:
    area = bbox_area_km2(bbox)
    if area > MAX_AREA_KM2:
        raise OverpassError(f"The road zone covers about {area:.0f} km2, the limit is {MAX_AREA_KM2:.0f} km2.")
    return _wrap(_get(roads_query(bbox), cache_dir, session, force), bbox)


def locate(lat: float, lon: float, n_stations: int = 5, n_cameras: int = 10, radii_km: Sequence[float] = (8, 20, 40),
           cache_dir: Optional[str] = None, session=None) -> dict:
    """The n nearest fire stations and cameras (straight line) around a point, without a user chosen radius.

    The search square grows through radii_km until both lists are COMPLETE, meaning the n-th object is closer than the
    half side of the square (so no closer object can hide outside it). If the largest square is not enough, the lists
    are returned incomplete and flagged as such."""
    from src.response.geo import bbox_around, haversine_m

    data, stations, cameras = None, [], []
    done_s = done_c = False
    for r in radii_km:
        data = fetch_points(bbox_around(lat, lon, r), cache_dir=cache_dir, session=session)
        stations = sorted(({**s, "dist_m": haversine_m(lat, lon, s["lat"], s["lon"])} for s in data["stations"]),
                          key=lambda x: x["dist_m"])
        cameras = sorted(({**c, "dist_m": haversine_m(lat, lon, c["lat"], c["lon"])} for c in data["cameras"]),
                         key=lambda x: x["dist_m"])
        done_s = len(stations) >= n_stations and stations[n_stations - 1]["dist_m"] <= r * 1000.0
        done_c = len(cameras) >= n_cameras and cameras[n_cameras - 1]["dist_m"] <= r * 1000.0
        if done_s and done_c:
            break
    return {"stations": stations[:n_stations], "cameras": cameras[:n_cameras], "radius_km": r,
            "stations_complete": done_s, "cameras_complete": done_c, "source": SOURCE,
            "fetched_utc": data["fetched_utc"], "from_cache": data["from_cache"],
            "osm_timestamp": data["osm_timestamp"]}
