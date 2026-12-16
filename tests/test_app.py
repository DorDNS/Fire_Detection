from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydeck")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OVERVIEW = str(ROOT / "app/pages/01_National_Overview.py")


@pytest.mark.parametrize("script", ["app/Home.py", "app/pages/01_National_Overview.py"])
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
