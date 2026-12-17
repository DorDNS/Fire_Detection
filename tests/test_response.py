import pytest

from src.response import overpass, pipeline, routing, traffic
from src.response.geo import bbox_around, haversine_m, nearest_index

import numpy as np

# Two parallel ways between A and D. Way 1 (residential) is short, way 2 (primary) is longer but faster.
LAT0, LON0 = 44.60, -0.80
STEP = 0.009  # about 1 km of latitude


def way(wid, highway, pts, maxspeed=None):
    return {"type": "way", "id": wid, "nodes": [p[0] for p in pts],
            "geometry": [{"lat": p[1], "lon": p[2]} for p in pts],
            "tags": {"highway": highway, **({"maxspeed": maxspeed} if maxspeed else {})}}


A, B, C, D = (1, LAT0, LON0), (2, LAT0 + STEP, LON0), (3, LAT0 + 2 * STEP, LON0), (4, LAT0 + 3 * STEP, LON0)
E, F = (5, LAT0 + 1.5 * STEP, LON0 + 0.03), (6, LAT0 + 3 * STEP, LON0 + 0.03)
DATA = {"osm3s": {"timestamp_osm_base": "2026-12-17T10:00:00Z"}, "elements": [
    way(10, "residential", [A, B, C, D]),
    way(11, "primary", [A, E, F, D]),
    {"type": "node", "id": 100, "lat": LAT0, "lon": LON0 + 0.0001, "tags": {"amenity": "fire_station", "name": "Caserne Sud"}},
    {"type": "way", "id": 101, "center": {"lat": LAT0 + 3 * STEP, "lon": LON0 + 0.0001},
     "tags": {"amenity": "fire_station"}},
    {"type": "node", "id": 200, "lat": LAT0 + STEP, "lon": LON0 + 0.001,
     "tags": {"man_made": "surveillance", "surveillance": "outdoor"}},
    {"type": "way", "id": 12, "nodes": [1, 2], "tags": {"highway": "residential"}},  # no geometry: skipped
]}


def test_parse_overpass():
    p = overpass.parse(DATA)
    assert len(p["roads"]) == 2 and len(p["cameras"]) == 1 and len(p["stations"]) == 2
    assert {s["name"] for s in p["stations"]} == {"Caserne Sud", "Fire station (unnamed)"}
    assert p["osm_timestamp"] == "2026-12-17T10:00:00Z"


def test_free_flow_speed_uses_maxspeed_or_defaults():
    assert routing.free_flow_kmh("residential", "50") == 50.0
    assert routing.free_flow_kmh("residential", "walk") == 30.0
    assert routing.free_flow_kmh("primary_link", None) == pytest.approx(70 * routing.LINK_SHARE)


def test_rush_hour_slows_roads_and_night_is_free_flow():
    for hw in ("primary", "residential", "motorway"):
        assert traffic.speed_factor(hw, 3) == 1.0
        assert traffic.speed_factor(hw, 8) < 1.0
    assert traffic.speed_factor("primary", 8) < traffic.speed_factor("motorway", 8)


def test_dijkstra_finds_shortest_time_and_hour_matters():
    g = routing.build_graph(overpass.parse(DATA)["roads"])
    a, _ = routing.nearest_node(g, LAT0, LON0)
    d, _ = routing.nearest_node(g, LAT0 + 3 * STEP, LON0)
    night, prev = routing.dijkstra(g, a, hour=3)
    rush, _ = routing.dijkstra(g, a, hour=8)
    assert d in night and rush[d] > night[d]
    edges = routing.path_edges(prev, d)
    assert edges[0][0] == a and edges[-1][1] == d
    assert routing.route_seconds(edges, 3) == pytest.approx(night[d], rel=1e-9)
    assert routing.route_seconds(edges, 8) > routing.route_seconds(edges, 3)
    # sanity: never faster than a straight line at the fastest default speed
    assert night[d] >= haversine_m(LAT0, LON0, LAT0 + 3 * STEP, LON0) / (110 / 3.6)


def test_nearest_node_respects_max_distance():
    g = routing.build_graph(overpass.parse(DATA)["roads"])
    assert routing.nearest_node(g, LAT0 + 0.5, LON0) is None
    assert routing.nearest_node(g, LAT0, LON0)[1] < 5


def test_horizon_context():
    areas = {1: 10.0, 3: 50.0, 6: 90.0}
    assert pipeline.horizon_context(18.5, areas) == {"horizon_h": 1, "area_ha": 10.0}
    assert pipeline.horizon_context(100, areas)["horizon_h"] == 3
    assert pipeline.horizon_context(500, areas) is None


def test_nearest_camera_and_geo():
    p = overpass.parse(DATA)
    cam = pipeline.nearest_camera(p["cameras"], LAT0, LON0)
    assert 90 < cam["distance_m"] < 1500
    assert pipeline.nearest_camera([], LAT0, LON0) is None
    s, w, n, e = bbox_around(LAT0, LON0, 5.0)
    assert haversine_m(s, LON0, n, LON0) == pytest.approx(10000, rel=0.01)
    assert nearest_index(np.array([]), np.array([]), 0, 0)[0] == -1


class FakeSession:
    def __init__(self, statuses):
        self.statuses, self.calls = list(statuses), []

    def post(self, url, **kw):
        self.calls.append(url)
        code = self.statuses.pop(0)
        return type("R", (), {"status_code": code, "json": lambda s: DATA})()


def test_fetch_falls_back_to_second_server_then_caches(tmp_path, monkeypatch):
    monkeypatch.delenv("OVERPASS_URL", raising=False)
    bbox = bbox_around(LAT0, LON0, 3.0)
    s = FakeSession([502, 200])
    first = overpass.fetch_roads(bbox, cache_dir=str(tmp_path), session=s)
    assert len(s.calls) == 2 and s.calls[0] != s.calls[1] and not first["from_cache"]
    again = overpass.fetch_roads(bbox, cache_dir=str(tmp_path), session=s)
    assert len(s.calls) == 2 and again["from_cache"] and len(again["roads"]) == 2


def test_fetch_reports_all_failures_and_refuses_huge_zones(tmp_path, monkeypatch):
    monkeypatch.delenv("OVERPASS_URL", raising=False)
    with pytest.raises(overpass.OverpassError, match="any Overpass server"):
        overpass.fetch_roads(bbox_around(LAT0, LON0, 3.0), cache_dir=str(tmp_path), session=FakeSession([502, 504]))
    with pytest.raises(overpass.OverpassError, match="limit"):
        overpass.fetch_roads(bbox_around(LAT0, LON0, 20.0), cache_dir=str(tmp_path), session=FakeSession([200]))


def test_fetch_skips_servers_that_answer_200_without_json_or_with_a_runtime_error(tmp_path, monkeypatch):
    monkeypatch.delenv("OVERPASS_URL", raising=False)

    class R:
        def __init__(self, body=None, text=""):
            self.status_code, self._b, self.text = 200, body, text

        def json(self):
            if self._b is None:
                raise ValueError("Expecting value")
            return self._b

    class S:
        def __init__(self):
            self.answers = [R(None, "<html>busy</html>"), R({"remark": "runtime error: Query timed out", "elements": []}),
                            R(DATA)]
            self.calls = 0

        def post(self, url, **kw):
            self.calls += 1
            return self.answers.pop(0)

    s = S()
    out = overpass.fetch_roads(bbox_around(LAT0, LON0, 3.0), cache_dir=str(tmp_path), session=s)
    assert s.calls == 3 and len(out["roads"]) == 2


class AlwaysData:
    def __init__(self):
        self.calls = 0

    def post(self, url, **kw):
        self.calls += 1
        return type("R", (), {"status_code": 200, "json": lambda s: DATA})()


def test_locate_stops_when_lists_are_complete_and_flags_incomplete_ones(tmp_path):
    s = AlwaysData()
    ok = overpass.locate(LAT0 + 0.0005, LON0, n_stations=2, n_cameras=1, radii_km=(4, 8), cache_dir=str(tmp_path),
                         session=s)
    assert s.calls == 1 and ok["stations_complete"] and ok["cameras_complete"] and ok["radius_km"] == 4
    assert [x["dist_m"] for x in ok["stations"]] == sorted(x["dist_m"] for x in ok["stations"])
    assert len(ok["cameras"]) == 1 and ok["cameras"][0]["dist_m"] > 0
    s2 = AlwaysData()
    few = overpass.locate(LAT0, LON0, n_stations=5, n_cameras=10, radii_km=(4, 8), cache_dir=str(tmp_path / "b"),
                          session=s2)
    assert s2.calls == 2 and few["radius_km"] == 8 and not few["stations_complete"] and len(few["stations"]) == 2
