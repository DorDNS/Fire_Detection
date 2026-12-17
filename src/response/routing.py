"""Road graph from OSM ways and shortest travel time (Dijkstra) with an hour dependent speed.

Simplifications, all of which make the result optimistic or approximate: every road is treated as two-way (one-way
streets ignored), no turn restrictions, no junction or traffic light delays, no closures, speeds are class defaults or
the numeric maxspeed tag, and emergency vehicle behaviour is only a single multiplier."""
from __future__ import annotations

import heapq
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.response.geo import haversine_m, nearest_index
from src.response.traffic import base_class, speed_factor

# Default free-flow speeds in km/h when no usable maxspeed tag exists. ASSUMPTIONS, not legal limits.
DEFAULT_SPEED_KMH = {"motorway": 110, "trunk": 90, "primary": 70, "secondary": 60, "tertiary": 50,
                     "unclassified": 40, "residential": 30}
LINK_SHARE = 0.7


def free_flow_kmh(highway: str, maxspeed: Optional[str]) -> float:
    if maxspeed:
        m = re.match(r"^\s*(\d{2,3})\s*(km/h)?\s*$", maxspeed)
        if m:
            return float(m.group(1))
    v = float(DEFAULT_SPEED_KMH.get(base_class(highway), 30))
    return v * LINK_SHARE if highway.endswith("_link") else v


class Graph:
    def __init__(self) -> None:
        self.index: Dict[int, int] = {}
        self.lat: List[float] = []
        self.lon: List[float] = []
        self.adj: List[List[Tuple[int, float, float, str]]] = []  # (to, length_m, free_flow_kmh, highway)

    def node(self, osm_id: int, lat: float, lon: float) -> int:
        i = self.index.get(osm_id)
        if i is None:
            i = len(self.lat)
            self.index[osm_id] = i
            self.lat.append(lat)
            self.lon.append(lon)
            self.adj.append([])
        return i

    def arrays(self):
        if not hasattr(self, "_arr") or len(self._arr[0]) != len(self.lat):
            self._arr = (np.array(self.lat), np.array(self.lon))
        return self._arr


def build_graph(roads: List[dict]) -> Graph:
    g = Graph()
    for r in roads:
        speed = free_flow_kmh(r["highway"], r.get("maxspeed"))
        ids = r["nodes"]
        for k in range(len(ids) - 1):
            a = g.node(ids[k], r["lats"][k], r["lons"][k])
            b = g.node(ids[k + 1], r["lats"][k + 1], r["lons"][k + 1])
            if a == b:
                continue
            d = haversine_m(r["lats"][k], r["lons"][k], r["lats"][k + 1], r["lons"][k + 1])
            g.adj[a].append((b, d, speed, r["highway"]))
            g.adj[b].append((a, d, speed, r["highway"]))
    return g


def edge_seconds(length_m: float, free_kmh: float, highway: str, hour: int, vehicle_factor: float = 1.0) -> float:
    kmh = max(free_kmh * speed_factor(highway, hour) * vehicle_factor, 3.0)
    return length_m / (kmh / 3.6)


def nearest_node(g: Graph, lat: float, lon: float, max_m: float = 1500.0) -> Optional[Tuple[int, float]]:
    lats, lons = g.arrays()
    i, d = nearest_index(lats, lons, lat, lon)
    return (i, d) if i >= 0 and d <= max_m else None


def dijkstra(g: Graph, source: int, hour: int, vehicle_factor: float = 1.0):
    """Travel time in seconds from source to every reachable node, plus predecessor links."""
    dist = {source: 0.0}
    prev: Dict[int, Tuple[int, float, float, str]] = {}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, length, kmh, hw in g.adj[u]:
            nd = d + edge_seconds(length, kmh, hw, hour, vehicle_factor)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = (u, length, kmh, hw)
                heapq.heappush(heap, (nd, v))
    return dist, prev


def path_edges(prev, target: int) -> List[Tuple[int, int, float, float, str]]:
    """Edges (from, to, length_m, free_flow_kmh, highway) from the source to target, source first."""
    out = []
    cur = target
    while cur in prev:
        u, length, kmh, hw = prev[cur]
        out.append((u, cur, length, kmh, hw))
        cur = u
    return out[::-1]


def route_seconds(edges, hour: int, vehicle_factor: float = 1.0) -> float:
    return sum(edge_seconds(length, kmh, hw, hour, vehicle_factor) for _, _, length, kmh, hw in edges)
