"""OWNER: A. Map helpers (pydeck)."""
from __future__ import annotations

from typing import Optional

import pydeck as pdk

from app.components.data_loader import department_geojson, zoom_for_bbox
from src.config.settings import load_territories

FILL = {"metropole": [31, 119, 180, 70], "overseas": [214, 96, 77, 110]}
DIM = [150, 150, 150, 30]
SELECTED = [255, 170, 0, 190]


def national_map(selected_territory: Optional[str] = None, selected_department: Optional[str] = None) -> pdk.Deck:
    territories = load_territories()
    features = []
    view_bbox = None
    for f in department_geojson()["features"]:
        p = f["properties"]
        t = territories[p["territory"]]
        in_scope = selected_territory in (None, p["territory"])
        is_selected = selected_department == p["code"]
        fill = SELECTED if is_selected else (FILL.get(t.kind, DIM) if in_scope else DIM)
        line = [20, 20, 20, 255] if is_selected else [60, 60, 60, 150 if in_scope else 60]
        features.append({"type": "Feature", "geometry": f["geometry"],
                         "properties": {"code": p["code"], "nom": p["nom"], "territory": p["territory"],
                                        "fill": fill, "line": line}})
        if is_selected:
            view_bbox = p["bbox"]
    layer = pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": features},
                      get_fill_color="properties.fill", get_line_color="properties.line",
                      line_width_min_pixels=1, stroked=True, filled=True, pickable=True)
    if view_bbox is None and selected_territory in territories:
        view_bbox = territories[selected_territory].bbox_wgs84
    if view_bbox is not None:
        view = pdk.ViewState(longitude=(view_bbox[0] + view_bbox[2]) / 2, latitude=(view_bbox[1] + view_bbox[3]) / 2,
                             zoom=zoom_for_bbox(view_bbox))
    else:
        view = pdk.ViewState(longitude=2.5, latitude=46.6, zoom=4.6)
    return pdk.Deck(layers=[layer], initial_view_state=view, map_style="light",
                    tooltip={"html": "<b>{nom}</b><br/>Department {code} ({territory})"})
