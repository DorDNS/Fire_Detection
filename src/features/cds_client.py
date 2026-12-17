"""Copernicus Climate Data Store (CDS) API client helper (OWNER: B).

Reads credentials from environment variables (never hardcoded):
  CDS_API_URL   - CDS API endpoint (default: https://cds.climate.copernicus.eu/api)
  CDS_API_KEY   - CDS API key (format: "UID:API_KEY" or just the key)

Provides a cached cdsapi.Client and a helper to download a CDS dataset to a
local NetCDF file. All functions degrade gracefully when credentials are
missing or the request fails.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cdsapi


@lru_cache(maxsize=1)
def _client() -> Optional[cdsapi.Client]:
    """Build a CDS client from environment variables.

    Returns None if CDS_API_KEY is not set (no credentials configured).
    """
    api_key = os.environ.get("CDS_API_KEY")
    api_url = os.environ.get("CDS_API_URL", "https://cds.climate.copernicus.eu/api")
    if not api_key:
        return None
    try:
        return cdsapi.Client(url=api_url, key=api_key)
    except Exception:
        return None


def download_dataset(
    dataset_id: str,
    request: dict,
    target: Path,
) -> bool:
    """Download a CDS dataset to ``target``.

    Returns True on success, False if credentials are missing or the download
    fails (caller should fall back to synthetic/flat data).
    """
    client = _client()
    if client is None:
        return False

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        client.retrieve(dataset_id, request, str(target))
        return target.exists() and target.stat().st_size > 0
    except Exception:
        return False
