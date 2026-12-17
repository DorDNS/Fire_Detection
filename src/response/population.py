"""Residents inside a simulated zone, from the INSEE 200 m grid (Filosofi, column `ind` = number of individuals).

The file is NOT in Git and NOT downloaded by the app. Accepted: the CSV (or a zip holding it) of the INSEE page, or the
shapefile / GeoPackage of the same page (read with pyogrio, only the tiles of the zone are read).
Method: INSEE tiles are squares of 200 m identified by an INSPIRE id that encodes the lower-left corner in EPSG:3035
(for example CRS3035RES200mN2890000E4310000). Each affected cell of the simulation grid takes the population density of
the tile that contains its centre, multiplied by the cell area. A tile missing from the file is counted as no resident.

Limits: residents of the reference year (not people present, so tourists and campers are missed), tiles flagged as
imputed are estimates, density is assumed uniform inside a tile, and the cell centre sampling is approximate for cells
much smaller than 200 m."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pyproj import Transformer

TILE_M = 200
ID_COLUMNS = ("idcar_200m", "idinspire", "id_inspire", "idcar200m")
POP_COLUMN = "ind"
IMPUTED_COLUMN = "i_est_200"
_ID_RE = re.compile(r"RES(\d+)mN(\d+)E(\d+)")


class PopulationError(RuntimeError):
    pass


def parse_inspire_id(value: str) -> Optional[Tuple[int, int, int]]:
    """(size_m, easting, northing) of the lower-left corner, or None if the id has another format."""
    m = _ID_RE.search(str(value))
    return (int(m.group(1)), int(m.group(3)), int(m.group(2))) if m else None


def _stream(path: Path):
    """A path string for a plain CSV, or a binary file object for the CSV inside a zip (one, or one metropolitan)."""
    if path.suffix.lower() != ".zip":
        return str(path)
    with zipfile.ZipFile(path) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
    if not csvs:
        raise PopulationError(f"No CSV inside {path.name}.")
    if len(csvs) > 1:
        met = [n for n in csvs if "met" in n.lower()]
        if len(met) != 1:
            raise PopulationError("Several CSV files in the zip, unzip it and give the metropolitan one: "
                                  + ", ".join(csvs))
        csvs = met
    return zipfile.ZipFile(path).open(csvs[0])


def _header(path: Path) -> str:
    s = _stream(path)
    if isinstance(s, str):
        with open(s, "rb") as f:
            line = f.readline()
    else:
        line = s.readline()
        s.close()
    return line.decode("utf-8", "replace")


def bbox_to_3035(bbox_wgs84: Sequence[float]) -> Tuple[float, float, float, float]:
    """(south, west, north, east) -> (e_min, n_min, e_max, n_max) in EPSG:3035."""
    s, w, n, e = bbox_wgs84
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    xs, ys = zip(*[tr.transform(lon, lat) for lon in (w, e) for lat in (s, n)])
    return min(xs), min(ys), max(xs), max(ys)


def _ingest(df, id_col: str, imp_col: Optional[str], tiles: dict, bounds) -> None:
    emin, nmin, emax, nmax = bounds
    parsed = df[id_col].map(parse_inspire_id)
    if len(parsed) and parsed.isna().all():
        raise PopulationError("Tile ids are not in the INSPIRE format (CRS3035RES200mN...E...).")
    imps = df[imp_col] if imp_col else pd.Series(0, index=df.index)
    for pid, ind, imp in zip(parsed, df[POP_COLUMN], imps):
        if pid is None or pd.isna(ind):
            continue
        size, e, n = pid
        if size == TILE_M and emin - TILE_M <= e <= emax and nmin - TILE_M <= n <= nmax:
            tiles[(e, n)] = (float(ind), int(imp) if not pd.isna(imp) else 0)


def _load_vector(p: Path, bbox_wgs84: Sequence[float]) -> dict:
    try:
        import pyogrio
    except ImportError as exc:
        raise PopulationError("Reading a shapefile or GeoPackage needs pyogrio: pip install pyogrio") from exc
    info = pyogrio.read_info(str(p))
    fields = {str(f).lower(): str(f) for f in info["fields"]}
    id_col = next((fields[c] for c in ID_COLUMNS if c in fields), None)
    if id_col is None or POP_COLUMN not in fields:
        raise PopulationError(f"Expected columns '{ID_COLUMNS[0]}' and '{POP_COLUMN}', found: "
                              f"{list(fields)[:12]}")
    imp_col = fields.get(IMPUTED_COLUMN)
    s, w, n, e = bbox_wgs84
    if not info.get("crs"):
        raise PopulationError("The file has no coordinate system (.prj missing).")
    minx, miny, maxx, maxy = Transformer.from_crs("EPSG:4326", info["crs"], always_xy=True).transform_bounds(w, s, e, n)
    cols = [id_col, fields[POP_COLUMN]] + ([imp_col] if imp_col else [])
    df = pyogrio.read_dataframe(str(p), columns=cols, bbox=(minx, miny, maxx, maxy), read_geometry=False)
    df.columns = [c.lower() for c in df.columns]
    tiles: dict = {}
    _ingest(df, id_col.lower(), imp_col.lower() if imp_col else None, tiles, bbox_to_3035(bbox_wgs84))
    return tiles


def convert_to_npz(src: str, out: str) -> int:
    """One-off conversion of a shapefile, GeoPackage or CSV of the whole country into a compact .npz (tile corner
    easting, northing, individuals, imputed flag), which then loads in about a second. Returns the number of tiles."""
    p = Path(src)
    if p.suffix.lower() in (".shp", ".gpkg"):
        import pyogrio

        fields = {str(f).lower(): str(f) for f in pyogrio.read_info(str(p))["fields"]}
        id_col = next((fields[c] for c in ID_COLUMNS if c in fields), None)
        if id_col is None or POP_COLUMN not in fields:
            raise PopulationError(f"Expected columns '{ID_COLUMNS[0]}' and '{POP_COLUMN}', found: {list(fields)[:12]}")
        imp = fields.get(IMPUTED_COLUMN)
        df = pyogrio.read_dataframe(str(p), columns=[id_col, fields[POP_COLUMN]] + ([imp] if imp else []),
                                    read_geometry=False)
        df.columns = [c.lower() for c in df.columns]
        id_col, imp = id_col.lower(), (imp.lower() if imp else None)
    else:
        first = _header(p)
        sep = ";" if first.count(";") > first.count(",") else ","
        df = pd.read_csv(_stream(p), sep=sep, low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]
        id_col = next((c for c in ID_COLUMNS if c in df.columns), None)
        if id_col is None or POP_COLUMN not in df.columns:
            raise PopulationError(f"Expected columns '{ID_COLUMNS[0]}' and '{POP_COLUMN}'")
        imp = IMPUTED_COLUMN if IMPUTED_COLUMN in df.columns else None
    parts = df[id_col].astype(str).str.extract(_ID_RE.pattern)
    ok = parts[0].notna()
    parts = parts[ok].astype("int64")
    size = parts[0].to_numpy()
    keep = size == TILE_M
    imps = df[imp].fillna(0).to_numpy()[ok.to_numpy()] if imp else np.zeros(int(ok.sum()))
    np.savez_compressed(out, e=parts[2].to_numpy()[keep].astype("int32"), n=parts[1].to_numpy()[keep].astype("int32"),
                        ind=df[POP_COLUMN].to_numpy()[ok.to_numpy()][keep].astype("float32"),
                        imp=imps[keep].astype("uint8"), source=np.array(p.name))
    return int(keep.sum())


def _load_npz(p: Path, bbox_wgs84: Sequence[float]) -> dict:
    z = np.load(p, allow_pickle=False)
    emin, nmin, emax, nmax = bbox_to_3035(bbox_wgs84)
    e, n = z["e"], z["n"]
    sel = (e >= emin - TILE_M) & (e <= emax) & (n >= nmin - TILE_M) & (n <= nmax)
    return {(int(a), int(b)): (float(c), int(d)) for a, b, c, d in zip(e[sel], n[sel], z["ind"][sel], z["imp"][sel])}


def find_file(folder: str) -> Optional[str]:
    """Best INSEE file in a folder: a CSV or zip first, else the metropolitan shapefile or GeoPackage."""
    d = Path(folder)
    if not d.is_dir():
        return None
    for pattern in ("*.npz", "*.csv", "*.zip", "*met*.shp", "*met*.gpkg", "*.gpkg", "*.shp"):
        hits = sorted(d.glob(pattern))
        if hits:
            return str(hits[0])
    return None


def load_tiles(path: str, bbox_wgs84: Sequence[float], chunksize: int = 200_000) -> Dict[Tuple[int, int], Tuple[float, int]]:
    """Tiles of the file that touch the bounding box: {(easting, northing): (individuals, imputed 0/1)}."""
    p = Path(path)
    if not p.exists():
        raise PopulationError(f"File not found: {path}")
    if p.suffix.lower() == ".npz":
        return _load_npz(p, bbox_wgs84)
    if p.suffix.lower() in (".shp", ".gpkg"):
        return _load_vector(p, bbox_wgs84)
    bounds = bbox_to_3035(bbox_wgs84)
    first = _header(p)
    sep = ";" if first.count(";") > first.count(",") else ","
    cols = [c.strip().lower() for c in first.strip().split(sep)]
    id_col = next((c for c in ID_COLUMNS if c in cols), None)
    if id_col is None or POP_COLUMN not in cols:
        raise PopulationError(f"Expected columns '{ID_COLUMNS[0]}' and '{POP_COLUMN}', found: {cols[:12]}")
    imp_col = IMPUTED_COLUMN if IMPUTED_COLUMN in cols else None
    use = [id_col, POP_COLUMN] + ([imp_col] if imp_col else [])
    tiles: Dict[Tuple[int, int], Tuple[float, int]] = {}
    reader = pd.read_csv(_stream(p), sep=sep, usecols=lambda c: c.strip().lower() in use, chunksize=chunksize,
                         low_memory=False)
    for chunk in reader:
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        _ingest(chunk, id_col, imp_col, tiles, bounds)
    return tiles


def population_in_mask(grid, mask: np.ndarray, tiles: Dict[Tuple[int, int], Tuple[float, int]]) -> dict:
    """Residents in the cells of `mask`, with the share that comes from imputed tiles."""
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return {"residents": 0.0, "imputed_share": 0.0, "cells": 0, "cells_without_tile": 0}
    cs = grid.cell_size_m
    x = grid.x_min + (cols + 0.5) * cs
    y = grid.y_max - (rows + 0.5) * cs
    e, n = Transformer.from_crs(grid.crs, "EPSG:3035", always_xy=True).transform(x, y)
    ke = (np.floor(np.asarray(e) / TILE_M) * TILE_M).astype(np.int64)
    kn = (np.floor(np.asarray(n) / TILE_M) * TILE_M).astype(np.int64)
    share = (cs * cs) / float(TILE_M * TILE_M)
    total = imputed = 0.0
    missing = 0
    for a, b in zip(ke, kn):
        t = tiles.get((int(a), int(b)))
        if t is None:
            missing += 1
            continue
        total += t[0] * share
        if t[1]:
            imputed += t[0] * share
    return {"residents": total, "imputed_share": (imputed / total) if total else 0.0, "cells": int(len(rows)),
            "cells_without_tile": missing}


if __name__ == "__main__":  # python -m src.response.population SOURCE OUT.npz
    import sys

    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m src.response.population SOURCE_FILE OUT.npz")
    print(convert_to_npz(sys.argv[1], sys.argv[2]), "tiles written to", sys.argv[2])
