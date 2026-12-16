"""Central configuration loader. Reads the YAML files in configs/."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


@dataclass(frozen=True)
class Territory:
    territory_id: str
    name: str
    kind: str
    crs_projected: str
    bbox_wgs84: tuple[float, float, float, float]
    center_wgs84: tuple[float, float]


def _load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def load_territories() -> dict[str, Territory]:
    raw = _load_yaml("territories.yaml")["territories"]
    return {
        tid: Territory(
            territory_id=tid,
            name=t["name"],
            kind=t["kind"],
            crs_projected=t["crs_projected"],
            bbox_wgs84=tuple(t["bbox_wgs84"]),
            center_wgs84=tuple(t["center_wgs84"]),
        )
        for tid, t in raw.items()
    }


def get_territory(territory_id: str) -> Territory:
    territories = load_territories()
    if territory_id not in territories:
        raise KeyError(f"Unknown territory '{territory_id}'. Known: {sorted(territories)}")
    return territories[territory_id]


@lru_cache(maxsize=None)
def load_grid_config() -> dict:
    return _load_yaml("grid.yaml")


@lru_cache(maxsize=None)
def load_simulation_config() -> dict:
    return _load_yaml("simulation.yaml")


@lru_cache(maxsize=None)
def load_data_sources() -> dict:
    return _load_yaml("data_sources.yaml")


@lru_cache(maxsize=None)
def _territories_raw() -> dict:
    return _load_yaml("territories.yaml")


def department_territory(code: str) -> str:
    """Territory id of a department code ('33' -> 'FR', '2A' -> 'COR', '974' -> 'RE')."""
    raw = _territories_raw()
    return raw.get("department_territory_overrides", {}).get(str(code), raw.get("department_default_territory", "FR"))
