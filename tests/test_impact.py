import io
import zipfile

import numpy as np
import pytest

from src.response import impact, population, species
from src.utils.geo import make_local_grid, to_wgs84

from pyproj import Transformer


@pytest.fixture
def grid():
    return make_local_grid(-0.65, 44.52, territory_id="FR", half_size_km=2.0, cell_size_m=100.0)  # 40 x 40 cells


def tile_id(e, n):
    return f"CRS3035RES200mN{int(n)}E{int(e)}"


def tile_of(grid, row, col):
    x, y = grid.cell_center(row, col)
    e, n = Transformer.from_crs(grid.crs, "EPSG:3035", always_xy=True).transform(x, y)
    return int(np.floor(e / 200) * 200), int(np.floor(n / 200) * 200)


def write_csv(path, grid, tiles, sep=";"):
    lines = [sep.join(["idcar_200m", "ind", "i_est_200", "men"])]
    for (e, n), ind, imp in tiles:
        lines.append(sep.join([tile_id(e, n), str(ind), str(imp), "3"]))
    lines.append(sep.join([tile_id(1000, 1000), "999", "0", "3"]))  # far away tile, must be ignored
    path.write_text("\n".join(lines))


def bbox_of(grid):
    lons, lats = [], []
    for (r, c) in ((0, 0), (grid.n_rows - 1, grid.n_cols - 1)):
        lo, la = to_wgs84(*grid.cell_center(r, c), grid.territory_id)
        lons.append(lo)
        lats.append(la)
    return (min(lats) - 0.01, min(lons) - 0.01, max(lats) + 0.01, max(lons) + 0.01)


def test_parse_inspire_id():
    assert population.parse_inspire_id("CRS3035RES200mN2890000E4310000") == (200, 4310000, 2890000)
    assert population.parse_inspire_id("whatever") is None


def test_population_density_times_cell_area(grid, tmp_path):
    mask = np.zeros(grid.shape, bool)
    mask[10:12, 10:12] = True  # 4 cells of 100 m = 4 * 1/4 of a 200 m tile
    keys = sorted({tile_of(grid, r, c) for r in (10, 11) for c in (10, 11)})
    f = tmp_path / "t.csv"
    write_csv(f, grid, [(k, 80, 1 if i == 0 else 0) for i, k in enumerate(keys)])
    tiles = population.load_tiles(str(f), bbox_of(grid))
    assert (1000, 1000) not in tiles and len(tiles) == len(keys)
    res = population.population_in_mask(grid, mask, tiles)
    assert res["residents"] == pytest.approx(80 * 4 * 0.25)  # 4 cells, each 1/4 of a tile worth 80
    assert 0 < res["imputed_share"] <= 1 and res["cells_without_tile"] == 0
    other = np.zeros(grid.shape, bool)
    other[30, 30] = True
    r2 = population.population_in_mask(grid, other, tiles)
    assert r2["residents"] == 0 and r2["cells_without_tile"] == 1
    assert population.population_in_mask(grid, np.zeros(grid.shape, bool), tiles)["cells"] == 0


def test_load_tiles_reads_comma_csv_and_zip_and_reports_bad_columns(grid, tmp_path):
    keys = [tile_of(grid, 10, 10)]
    f = tmp_path / "t.csv"
    write_csv(f, grid, [(keys[0], 50, 0)], sep=",")
    assert population.load_tiles(str(f), bbox_of(grid))[keys[0]] == (50.0, 0)
    z = tmp_path / "t.zip"
    with zipfile.ZipFile(z, "w") as zz:
        zz.write(f, "carreaux_met.csv")
    assert population.load_tiles(str(z), bbox_of(grid))[keys[0]] == (50.0, 0)
    z2 = tmp_path / "two.zip"
    with zipfile.ZipFile(z2, "w") as zz:
        zz.write(f, "a.csv")
        zz.write(f, "b.csv")
    with pytest.raises(population.PopulationError, match="Several"):
        population.load_tiles(str(z2), bbox_of(grid))
    bad = tmp_path / "bad.csv"
    bad.write_text("a;b\n1;2\n")
    with pytest.raises(population.PopulationError, match="Expected columns"):
        population.load_tiles(str(bad), bbox_of(grid))
    with pytest.raises(population.PopulationError, match="not found"):
        population.load_tiles(str(tmp_path / "missing.csv"), bbox_of(grid))


class Resp:
    def __init__(self, body, code=200):
        self.status_code, self._b = code, body

    def json(self):
        return self._b


def gbif_page(n, species_name, cls, total, end):
    return {"count": total, "endOfRecords": end,
            "results": [{"species": species_name, "class": cls, "kingdom": "Animalia"} for _ in range(n)]}


class GbifSession:
    def __init__(self, pages):
        self.pages, self.params = list(pages), []

    def get(self, url, params=None, **kw):
        self.params.append(params)
        return Resp(self.pages.pop(0))


def test_hull_wkt_is_counter_clockwise_polygon(grid):
    mask = np.zeros(grid.shape, bool)
    mask[10:14, 10:15] = True
    wkt = species.hull_wkt(grid, mask)
    assert wkt.startswith("POLYGON((") and species.hull_wkt(grid, np.zeros(grid.shape, bool)) is None
    pts = [tuple(map(float, p.split())) for p in wkt[9:-2].split(",")]
    area2 = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
    assert area2 > 0  # counter-clockwise, as GBIF requires


def test_fetch_and_summarise_species_with_paging_and_truncation(tmp_path):
    s = GbifSession([gbif_page(3, "Sus scrofa", "Mammalia", 700, False), gbif_page(2, "Buteo buteo", "Aves", 700, False)])
    data = species.fetch_records("POLYGON((0 0,1 0,1 1,0 0))", max_pages=2, session=s, cache_dir=str(tmp_path))
    assert s.params[0]["limit"] == 300 and s.params[1]["offset"] == 300 and s.params[0]["hasGeospatialIssue"] == "false"
    assert "CC0_1_0" in s.params[0]["license"] and "CC_BY_NC_4_0" not in s.params[0]["license"]
    assert data["truncated"] and data["total"] == 700
    summ = species.summarise(data)
    assert summ["species"] == 2 and summ["records"] == 5 and summ["top_species"][0]["species"] == "Sus scrofa"
    assert summ["by_class"] == {"Mammalia": 1, "Aves": 1}
    again = species.fetch_records("POLYGON((0 0,1 0,1 1,0 0))", max_pages=2, session=GbifSession([]), cache_dir=str(tmp_path))
    assert again == data  # served from the cache


def test_gbif_errors_are_explicit(tmp_path):
    class Bad:
        def get(self, *a, **k):
            return Resp({}, 503)

    with pytest.raises(species.GbifError, match="503"):
        species.fetch_records("POLYGON((0 0,1 0,1 1,0 0))", session=Bad(), cache_dir=str(tmp_path))


def test_compute_impact_parts_fail_independently(grid, tmp_path):
    m1 = np.zeros(grid.shape, bool)
    m1[10:12, 10:12] = True
    m6 = m1.copy()
    m6[10:14, 10:14] = True
    aff = {1: m1, 3: m1, 6: m6}
    s = GbifSession([gbif_page(1, "Sus scrofa", "Mammalia", 1, True)] * 3)
    out = impact.compute_impact(grid, aff, str(tmp_path / "missing.csv"), session=s, cache_dir=str(tmp_path))
    assert "not found" in out["pop_error"] and out["species_error"] is None
    assert out["rows"][6]["residents"] is None and out["rows"][6]["species"] == 1
    assert out["rows"][6]["area_ha"] > out["rows"][1]["area_ha"]
    keys = sorted({tile_of(grid, r, c) for r in range(10, 14) for c in range(10, 14)})
    f = tmp_path / "t.csv"
    write_csv(f, grid, [(k, 40, 0) for k in keys])

    class Down:
        def get(self, *a, **k):
            return Resp({}, 500)

    out2 = impact.compute_impact(grid, aff, str(f), session=Down(), cache_dir=str(tmp_path / "c2"))
    assert out2["pop_error"] is None and "500" in out2["species_error"]
    assert out2["rows"][6]["residents"] > out2["rows"][1]["residents"] > 0 and out2["rows"][1]["species"] is None


def test_find_file_prefers_csv_then_metropolitan_shapefile(tmp_path):
    assert population.find_file(str(tmp_path / "nope")) is None
    (tmp_path / "x_mart.shp").write_text("")
    (tmp_path / "x_met.shp").write_text("")
    assert population.find_file(str(tmp_path)).endswith("x_met.shp")
    (tmp_path / "a.csv").write_text("")
    assert population.find_file(str(tmp_path)).endswith("a.csv")


def test_shapefile_with_lambert93_is_read_by_bbox(grid, tmp_path):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    from shapely.geometry import box
    keys = sorted({tile_of(grid, r, c) for r in range(10, 14) for c in range(10, 14)})
    to93 = Transformer.from_crs("EPSG:3035", "EPSG:2154", always_xy=True)
    geoms = []
    for e, n in keys + [(1000, 1000)]:
        x0, y0 = to93.transform(e, n)
        geoms.append(box(x0, y0, x0 + 200, y0 + 200))
    ids = [tile_id(e, n) for e, n in keys] + [tile_id(1000, 1000)]
    df = gpd.GeoDataFrame({"Idcar_200m": ids, "Ind": [40.0] * len(ids), "I_est_200": [0] * len(ids)},
                          geometry=geoms, crs="EPSG:2154")
    f = tmp_path / "Filosofi_met.shp"
    df.to_file(f)
    tiles = population.load_tiles(str(f), bbox_of(grid))
    assert set(tiles) == set(keys)
    mask = np.zeros(grid.shape, bool)
    mask[10:14, 10:14] = True
    assert population.population_in_mask(grid, mask, tiles)["residents"] == pytest.approx(40 * 16 * 0.25)


def test_npz_conversion_round_trip(grid, tmp_path):
    keys = sorted({tile_of(grid, r, c) for r in range(10, 14) for c in range(10, 14)})
    f = tmp_path / "t.csv"
    write_csv(f, grid, [(k, 40, 1) for k in keys])
    out = tmp_path / "t.npz"
    assert population.convert_to_npz(str(f), str(out)) == len(keys) + 1  # plus the far away tile
    tiles = population.load_tiles(str(out), bbox_of(grid))
    assert set(tiles) == set(keys) and all(v == (40.0, 1) for v in tiles.values())
    assert population.find_file(str(tmp_path)).endswith("t.npz")
