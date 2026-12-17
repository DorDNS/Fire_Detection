import pytest

from src.config.settings import get_territory, load_territories
from src.utils.geo import find_territory, make_local_grid, tile_id, to_projected, to_wgs84
from src.utils.provenance import fire_observation


def test_all_territories_have_projected_crs_and_valid_bbox():
    for t in load_territories().values():
        lon_min, lat_min, lon_max, lat_max = t.bbox_wgs84
        assert lon_min < lon_max and lat_min < lat_max
        assert t.crs_projected.startswith("EPSG:")


def test_overseas_not_forced_into_lambert93():
    for tid in ["GP", "MQ", "GF", "RE", "YT"]:
        assert get_territory(tid).crs_projected != "EPSG:2154"
    assert get_territory("FR").crs_projected == "EPSG:2154"


def test_roundtrip_projection_all_territories():
    for t in load_territories().values():
        lon, lat = t.center_wgs84
        x, y = to_projected(lon, lat, t.territory_id)
        lon2, lat2 = to_wgs84(x, y, t.territory_id)
        assert lon2 == pytest.approx(lon, abs=1e-6)
        assert lat2 == pytest.approx(lat, abs=1e-6)


def test_find_territory():
    assert find_territory(-0.58, 44.84) == "FR"  # Bordeaux (Gironde)
    assert find_territory(9.1, 42.2) == "COR"
    assert find_territory(55.5, -21.1) == "RE"
    assert find_territory(0.0, 0.0) is None


def test_local_grid_gironde_and_reunion():
    g = make_local_grid(-0.58, 44.84, half_size_km=10, cell_size_m=250)
    assert g.territory_id == "FR" and g.shape == (80, 80)
    assert g.cell_area_ha == pytest.approx(6.25)
    r, c = g.lonlat_to_rowcol(-0.58, 44.84)
    assert g.contains(r, c) and abs(r - 40) <= 1 and abs(c - 40) <= 1
    g2 = make_local_grid(55.5, -21.1, half_size_km=5, cell_size_m=100)
    assert g2.territory_id == "RE" and g2.crs == "EPSG:2975"


def test_local_grid_rejects_too_fine_cells_and_outside_points():
    with pytest.raises(ValueError):
        make_local_grid(-0.58, 44.84, cell_size_m=10)
    with pytest.raises(ValueError):
        make_local_grid(0.0, 0.0)


def test_tile_id_stable():
    x, y = to_projected(-0.58, 44.84, "FR")
    assert tile_id(x, y, "FR") == tile_id(x + 10, y + 10, "FR")


def test_fire_observation_contract():
    o = fire_observation("image_upload", "FR", "smoke", 0.8)
    assert o["geolocation_status"] == "unknown" and o["geometry"] is None
    with pytest.raises(ValueError):
        fire_observation("image_upload", "FR", "banana")


def test_department_territory_mapping():
    from src.config.settings import department_territory

    assert department_territory("33") == "FR"
    assert department_territory("2A") == "COR"
    assert department_territory("974") == "RE"
