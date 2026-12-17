"""Metrics of a simulated fire zone: area, residents (INSEE) and recorded animal species (GBIF), per horizon.

Each part fails on its own: a missing INSEE file does not prevent the species list, and the reverse."""
from __future__ import annotations

from typing import Dict, Optional

from src.response import population, species


def compute_impact(grid, affected: Dict[int, object], insee_path: Optional[str], session=None,
                   cache_dir: Optional[str] = None, max_pages: int = 5) -> dict:
    from src.exposure_bbox import footprint_bbox

    out = {"rows": {}, "pop_error": None, "species_error": None, "top_species": [], "by_class": {}}
    hmax = max(affected)
    tiles = None
    if insee_path:
        try:
            tiles = population.load_tiles(insee_path, footprint_bbox(grid, affected[hmax]))
        except population.PopulationError as exc:
            out["pop_error"] = str(exc)
    else:
        out["pop_error"] = "No INSEE file given."
    for h in sorted(affected):
        mask = affected[h]
        row = {"area_ha": float(mask.sum()) * grid.cell_area_ha, "cells": int(mask.sum()), "residents": None,
               "imputed_share": None, "species": None, "records": None, "species_truncated": None}
        if tiles is not None:
            p = population.population_in_mask(grid, mask, tiles)
            row.update(residents=p["residents"], imputed_share=p["imputed_share"])
        if out["species_error"] is None:
            wkt = species.hull_wkt(grid, mask)
            if wkt:
                try:
                    s = species.summarise(species.fetch_records(wkt, max_pages=max_pages, session=session,
                                                                cache_dir=cache_dir))
                    row.update(species=s["species"], records=s["records"], species_truncated=s["truncated"])
                    if h == hmax:
                        out["top_species"], out["by_class"] = s["top_species"], s["by_class"]
                except species.GbifError as exc:
                    out["species_error"] = str(exc)
        out["rows"][h] = row
    return out
