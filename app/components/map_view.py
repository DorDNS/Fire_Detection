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


# ---------------------------------------------------------------- choropleths (historical fires, susceptibility)
SEQUENTIAL = [[255, 255, 204, 210], [254, 217, 118, 215], [253, 141, 60, 220], [227, 26, 28, 225], [128, 0, 38, 230]]
NO_VALUE = [200, 200, 200, 90]
ZERO = [235, 240, 245, 200]


def class_breaks(values, n_classes: int = 5) -> list[float]:
    """Upper bounds of quantile classes over the strictly positive values (empty if there are none)."""
    import numpy as np

    pos = np.asarray([v for v in values if v is not None and v > 0], dtype=float)
    if pos.size == 0:
        return []
    return sorted(set(np.quantile(pos, np.linspace(0, 1, n_classes + 1)[1:]).round(2).tolist()))


def color_for(value, breaks: list[float]) -> list[int]:
    if value is None or value != value:
        return NO_VALUE
    if value <= 0 or not breaks:
        return ZERO
    offset = len(SEQUENTIAL) - len(breaks)
    for i, b in enumerate(breaks):
        if value <= b:
            return SEQUENTIAL[i + offset]
    return SEQUENTIAL[-1]


def choropleth_map(values: dict, labels: dict, breaks: list[float], selected_territory: Optional[str] = None,
                   selected_department: Optional[str] = None) -> pdk.Deck:
    """Departments coloured by value (dict code -> float or None). labels: code -> tooltip text."""
    territories = load_territories()
    features, view_bbox = [], None
    for f in department_geojson()["features"]:
        p = f["properties"]
        in_scope = selected_territory in (None, p["territory"])
        is_selected = selected_department == p["code"]
        fill = list(color_for(values.get(p["code"]), breaks))
        if not in_scope:
            fill[3] = 40
        features.append({"type": "Feature", "geometry": f["geometry"],
                         "properties": {"code": p["code"], "nom": p["nom"], "territory": p["territory"], "fill": fill,
                                        "line": [20, 20, 20, 255] if is_selected else [80, 80, 80, 120],
                                        "label": labels.get(p["code"], "No record in BDIFF")}})
        if is_selected:
            view_bbox = p["bbox"]
    layer = pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": features},
                      get_fill_color="properties.fill", get_line_color="properties.line",
                      line_width_min_pixels=1, stroked=True, filled=True, pickable=True)
    if view_bbox is None and selected_territory in territories:
        view_bbox = territories[selected_territory].bbox_wgs84
    view = (pdk.ViewState(longitude=(view_bbox[0] + view_bbox[2]) / 2, latitude=(view_bbox[1] + view_bbox[3]) / 2,
                          zoom=zoom_for_bbox(view_bbox)) if view_bbox is not None
            else pdk.ViewState(longitude=2.5, latitude=46.6, zoom=4.6))
    return pdk.Deck(layers=[layer], initial_view_state=view, map_style="light",
                    tooltip={"html": "<b>{nom}</b> ({code})<br/>{label}"})


def legend_html(breaks: list[float], unit: str, low_label: str | None = "0") -> str:
    """Small HTML legend matching color_for()."""
    def swatch(c, text):
        return (f'<span style="display:inline-block;width:14px;height:14px;margin:0 4px -2px 10px;'
                f'background:rgba({c[0]},{c[1]},{c[2]},{c[3] / 255:.2f});border:1px solid #888"></span>{text}')

    items = [swatch(NO_VALUE, "no record / no data")] + ([swatch(ZERO, low_label)] if low_label else [])
    offset = len(SEQUENTIAL) - len(breaks)
    for i, b in enumerate(breaks):
        text = f"up to {b:g} {unit}" if i == 0 else f"{breaks[i - 1]:g} – {b:g} {unit}"
        items.append(swatch(SEQUENTIAL[i + offset], text))
    return '<div style="font-size:0.85rem">' + "".join(items) + "</div>"
