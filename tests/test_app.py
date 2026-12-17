from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydeck")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OVERVIEW = str(ROOT / "app/pages/01_National_Overview.py")


@pytest.mark.parametrize("script", ["app/Home.py", "app/pages/01_National_Overview.py",
                                    "app/pages/02_Fire_Detection.py", "app/pages/05_Emergency_Response.py",
                                    "app/pages/06_Data_and_Methodology.py"])
def test_page_runs_without_exception(script):
    at = AppTest.from_file(str(ROOT / script), default_timeout=60).run()
    assert not at.exception


def test_overview_territory_and_department_selection():
    at = AppTest.from_file(OVERVIEW, default_timeout=60).run()
    at.selectbox[0].select("RE: Reunion").run()
    assert not at.exception
    assert at.selectbox[1].options == ["All departments", "974: La Réunion"]
    at.selectbox[1].select("974: La Réunion").run()
    assert not at.exception


def test_departments_mapped_to_territories():
    from collections import Counter

    from app.components.data_loader import department_geojson

    feats = department_geojson()["features"]
    counts = Counter(f["properties"]["territory"] for f in feats)
    assert len(feats) == 101
    assert counts == {"FR": 94, "COR": 2, "GP": 1, "MQ": 1, "GF": 1, "RE": 1, "YT": 1}
    for f in feats:
        lon_min, lat_min, lon_max, lat_max = f["properties"]["bbox"]
        assert lon_min < lon_max and lat_min < lat_max


def test_every_dataset_is_documented_and_licences_are_honest():
    import yaml

    catalog = yaml.safe_load((ROOT / "configs/datasets_used.yaml").read_text())
    doc = (ROOT / "docs/data_catalog.md").read_text()
    for d in catalog["datasets"]:
        assert d["id"] in doc, f"{d['id']} missing from docs/data_catalog.md"
        assert d["licence"].strip() and d["licence_status"].strip()
    d_fire = next(d for d in catalog["datasets"] if d["id"] == "d_fire")
    assert "No licence name" in d_fire["licence"]  # must not be silently replaced by an invented licence


def test_detection_page_youtube_source_rejects_invalid_link():
    at = AppTest.from_file(str(ROOT / "app/pages/02_Fire_Detection.py"), default_timeout=60).run()
    at.radio(key="video_source").set_value("YouTube link").run()
    assert not at.exception
    at.text_input[0].set_value("https://example.com/video").run()
    next(b for b in at.button if b.label == "Download this video").click().run()
    assert not at.exception
    assert any("youtube.com or youtu.be" in e.value for e in at.error)


def test_response_page_estimates_from_a_point(monkeypatch):
    from src.response import overpass
    from test_response import DATA, LAT0, LON0

    parsed = overpass.parse(DATA)
    lat, lon = LAT0 + 0.018, LON0  # 2 km from one station, 1 km from the other

    def fake_locate(la, lo, *a, **k):
        from src.response.geo import haversine_m
        st_ = sorted(({**x, "dist_m": haversine_m(la, lo, x["lat"], x["lon"])} for x in parsed["stations"]),
                     key=lambda x: x["dist_m"])
        cams = [{**c, "dist_m": haversine_m(la, lo, c["lat"], c["lon"])} for c in parsed["cameras"]]
        return {"stations": st_, "cameras": cams, "radius_km": 8, "stations_complete": False,
                "cameras_complete": False, "source": overpass.SOURCE, "fetched_utc": "2026-12-17T00:00:00+00:00",
                "from_cache": True, "osm_timestamp": None}

    def fake_roads(bbox, **kw):
        return {"roads": parsed["roads"]}

    monkeypatch.setattr(overpass, "locate", fake_locate)
    monkeypatch.setattr(overpass, "fetch_roads", fake_roads)
    at = AppTest.from_file(str(ROOT / "app/pages/05_Emergency_Response.py"), default_timeout=90)
    at.session_state["resp_point"] = (lat, lon)
    at.run()
    assert not at.exception
    next(b for b in at.button if "Estimate" in b.label).click().run()
    assert not at.exception
    run = at.session_state["resp_run"]
    assert run["best"] is not None and run["best"]["minutes"] > 0 and len(run["best"]["by_hour"]) == 24
    assert len(run["rows"]) == 2 and len(run["camera_rows"]) == 1
