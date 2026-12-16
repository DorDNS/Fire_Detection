"""Provenance records attached to every output (source ids, versions, timestamps in UTC)."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


def provenance(sources: dict[str, str], model_version: str | None = None, **extra) -> dict:
    return {
        "created_utc": utc_now_iso(),
        "sources": sources,
        "model_version": model_version,
        **extra,
    }


def fire_observation(
    source: str,
    territory_id: str | None,
    cls: str,
    confidence: float | None = None,
    geometry: dict | None = None,
    geolocation_status: str = "unknown",
    timestamp_utc: str | None = None,
    model_version: str | None = None,
    source_record_id: str | None = None,
) -> dict:
    """Contract 11.1 of the architecture document."""
    if source not in {"image_upload", "firms", "effis", "bdiff"}:
        raise ValueError(f"Invalid source: {source}")
    if cls not in {"fire", "smoke", "thermal_anomaly", "historical_fire"}:
        raise ValueError(f"Invalid class: {cls}")
    if geolocation_status not in {"verified", "approximate", "unknown"}:
        raise ValueError(f"Invalid geolocation_status: {geolocation_status}")
    return {
        "observation_id": new_id(),
        "source": source,
        "timestamp_utc": timestamp_utc,
        "territory_id": territory_id,
        "geometry": geometry,
        "geolocation_status": geolocation_status,
        "class": cls,
        "confidence": confidence,
        "model_version": model_version,
        "source_record_id": source_record_id,
    }
