"""Vegetation / fuel-proxy feature builder for Model 2 (OWNER: B).

Builds a fuel-code grid from Copernicus CDS land cover data (preferred) or
falls back to ESA WorldCover via /vsicurl/ if CDS is not configured.

Land cover is used as a FUEL PROXY ONLY — it is NOT a fuel load map.
Mapping (land cover class -> fuel code):
    0 -> NON_FUEL           : built-up, permanent water, bare/sparse rock
    1..N -> combustible     : tree cover, shrubland, grassland, cropland,
                              herbaceous wetland, mangroves, moss/lichen
Snow/ice is treated as non-fuel.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
import rasterio.warp
import requests

from src.features.cds_client import download_dataset


# ESA WorldCover class IDs (v100, 2020) — used as fallback only
WC_TREE_COVER = 10
WC_SHRUBLAND = 20
WC_GRASSLAND = 30
WC_CROPLAND = 40
WC_BUILT_UP = 50
WC_BARE_SPARSE = 60
WC_SNOW_ICE = 70
WC_PERMANENT_WATER = 80
WC_HERBACEOUS_WETLAND = 90
WC_MANGROVES = 95
WC_MOSS_LICHEN = 100

# Non-fuel classes (never burn)
NON_FUEL_CLASSES = {
    WC_BUILT_UP, WC_BARE_SPARSE, WC_SNOW_ICE,
    WC_PERMANENT_WATER,
}

# Source info
FUEL_SOURCE_ID_CDS = "copernicus_cds_land_cover"
FUEL_SOURCE_ID_ESA = "esa_worldcover"
FUEL_NATIVE_RESOLUTION_M = 10

# CDS land cover dataset ID — verified against CDS catalogue:
# https://cds.climate.copernicus.eu/cdsapp#!/dataset/satellite-land-cover
CDS_LAND_COVER_DATASET_ID = "satellite-land-cover"


def _worldcover_tile(lat: float, lon: float) -> str:
    """ESA WorldCover tile name for a lat/lon, e.g. N42W003.

    Tiles are 3 deg x 3 deg. Latitude bands: N00-N84 (2 digits), S00-S84.
    Longitude bands: E000-E357, W000-W357 (3 digits).
    Bordeaux (44.84N, 0.58W) -> N42W003.
    """
    # Latitude: floor to nearest 3-degree band (2 digits)
    lat_band = int(abs(lat) // 3) * 3
    lat_dir = "N" if lat >= 0 else "S"
    # Longitude: ceil to nearest 3-degree band (so 0-3W -> W003, not W000)
    lon_band = int(-(-abs(lon) // 3)) * 3  # ceiling division
    lon_dir = "E" if lon >= 0 else "W"
    return f"{lat_dir}{lat_band:02d}{lon_dir}{lon_band:03d}"


def map_worldcover_to_fuel(worldcover_array: np.ndarray) -> np.ndarray:
    """Map a raw ESA WorldCover array to fuel codes (pure function, testable).

    Combustible classes keep their original ESA WorldCover code so that
    physics.fuel_factor() can differentiate between forest, shrubland,
    grassland, cropland, etc. Non-combustible classes map to 0 (NON_FUEL).
    """
    fuel = worldcover_array.copy().astype(int)
    for cls in NON_FUEL_CLASSES:
        fuel[worldcover_array == cls] = 0
    return fuel


def _cds_fuel_request(
    lat: float,
    lon: float,
    cell_size_m: float,
    n_rows: int,
    n_cols: int,
) -> dict:
    """Build a CDS request for land cover around a point.

    Parameters match the CDS satellite-land-cover dataset schema:
      variable: ["all"]
      year: [recent year]
      version: ["v2_1_1"]
      area: [north, west, south, east] in degrees
    """
    # Approximate degrees per metre (varies with latitude, but fine for a
    # local grid of a few km).
    deg_per_m = 1.0 / 111_320.0
    half_deg = (max(n_rows, n_cols) * cell_size_m / 2.0) * deg_per_m
    return {
        "variable": ["all"],
        "year": ["2019"],
        "version": ["v2_1_1"],
        "area": [
            lat + half_deg,   # north
            lon - half_deg,   # west
            lat - half_deg,   # south
            lon + half_deg,   # east
        ],
    }


def load_fuel_proxy_cds(
    lat: float,
    lon: float,
    rows: slice,
    cols: slice,
    transform,
    crs: str,
    cell_size_m: float,
) -> Optional[np.ndarray]:
    """Load fuel proxy from Copernicus CDS land cover.

    Returns a fuel-code array matching the destination grid shape, or None
    if CDS is not configured or the download fails.
    """
    n_rows = rows.stop - rows.start
    n_cols = cols.stop - cols.start
    target = Path("data/interim") / f"fuel_{lat:.4f}_{lon:.4f}_{cell_size_m}m.nc"

    request = _cds_fuel_request(lat, lon, cell_size_m, n_rows, n_cols)
    if not download_dataset(CDS_LAND_COVER_DATASET_ID, request, target):
        return None

    try:
        with rasterio.open(target) as src:
            fuel_raw = np.empty((n_rows, n_cols), dtype=np.uint8)
            rasterio.warp.reproject(
                source=rasterio.band(src, 1),
                destination=fuel_raw,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.nearest,
            )
        return map_worldcover_to_fuel(fuel_raw)
    except Exception:
        return None


def load_fuel_proxy_esa(
    lat: float,
    lon: float,
    rows: slice,
    cols: slice,
    transform,
    crs: str,
    cell_size_m: float,
) -> np.ndarray:
    """Load fuel proxy from ESA WorldCover (real data, downloaded locally).

    Downloads the ESA WorldCover tile to data/raw/ on first use, then reads it
    locally with rasterio. No /vsicurl/ dependency — works reliably in any
    environment.

    Raises RuntimeError if the tile cannot be downloaded or read.
    """
    from pathlib import Path

    FUEL_TILE_URL_TEMPLATE = (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
        "v100/2020/map/ESA_WorldCover_10m_2020_v100_{tile}_Map.tif"
    )
    tile = _worldcover_tile(lat, lon)
    url = FUEL_TILE_URL_TEMPLATE.format(tile=tile)

    # Cache the tile locally
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_path = raw_dir / f"ESA_WorldCover_10m_2020_v100_{tile}_Map.tif"

    if not local_path.exists():
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            local_path.write_bytes(r.content)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download ESA WorldCover tile '{tile}' from {url}: {exc}"
            ) from exc

    # Read locally with rasterio
    try:
        with rasterio.open(str(local_path)) as src:
            n_rows = rows.stop - rows.start
            n_cols = cols.stop - cols.start
            fuel_raw = np.empty((n_rows, n_cols), dtype=np.uint8)
            rasterio.warp.reproject(
                source=rasterio.band(src, 1),
                destination=fuel_raw,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.nearest,
            )
    except Exception as exc:
        raise RuntimeError(
            f"Could not read ESA WorldCover tile '{tile}' from {local_path}: {exc}"
        ) from exc

    return map_worldcover_to_fuel(fuel_raw)


@dataclass(frozen=True)
class FuelMap:
    fuel: np.ndarray  # int codes, shape (n_rows, n_cols)
    source_id: str
    native_resolution_m: int
    note: str


def load_fuel_proxy(
    rows: slice,
    cols: slice,
    transform,
    crs: str,
    cell_size_m: float,
) -> FuelMap:
    """Load fuel proxy for a raster window.

    Tries Copernicus CDS first (if CDS_API_KEY is configured), then falls back
    to ESA WorldCover via /vsicurl/. Raises if both fail.
    """
    # Compute grid centre in WGS84 for CDS request
    import numpy as np
    cx = transform.c + transform.a * (cols.start + cols.stop) / 2.0
    cy = transform.f + transform.e * (rows.start + rows.stop) / 2.0
    # We need lat/lon; transform is in the destination CRS. For a rough CDS
    # request we use the centre point in WGS84. The exact reprojection is
    # handled by rasterio.warp.reproject after download.
    # For CDS bbox we approximate using the transform's units.
    # If CRS is projected (metres), convert centre to WGS84 for CDS bbox.
    from pyproj import Transformer
    try:
        t_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = t_wgs84.transform(cx, cy)
    except Exception:
        lon, lat = cx, cy  # fallback: assume already WGS84

    # Try CDS first
    fuel = load_fuel_proxy_cds(lat, lon, rows, cols, transform, crs, cell_size_m)
    if fuel is not None:
        return FuelMap(
            fuel=fuel,
            source_id=FUEL_SOURCE_ID_CDS,
            native_resolution_m=FUEL_NATIVE_RESOLUTION_M,
            note=(
                "Land cover from Copernicus CDS. Fuel proxy only; not a "
                "fuel load map. 0 = non-fuel (built-up, water, bare rock)."
            ),
        )

    # Fall back to ESA WorldCover
    fuel = load_fuel_proxy_esa(lat, lon, rows, cols, transform, crs, cell_size_m)
    return FuelMap(
        fuel=fuel,
        source_id=FUEL_SOURCE_ID_ESA,
        native_resolution_m=FUEL_NATIVE_RESOLUTION_M,
        note=(
            "Land cover from ESA WorldCover (/vsicurl/). Fuel proxy only; "
            "not a fuel load map. 0 = non-fuel (built-up, water, bare rock)."
        ),
    )
