"""BDIFF (Base de Données des Incendies de Forêt en France): loader, department x year summary, audit.

The BDIFF is aggregated per commune (INSEE code): events are attached to their commune and department,
never to an invented GPS point.

    python -m src.history.bdiff --raw data/raw/bdiff

reads every export (.zip as downloaded from bdiff.agriculture.gouv.fr, or .csv) in the folder and writes
data/reference/bdiff_department_year.csv, data/reference/bdiff_meta.json and docs/bdiff_audit.md.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data" / "reference"
SUMMARY_CSV = REFERENCE / "bdiff_department_year.csv"
META_JSON = REFERENCE / "bdiff_meta.json"
AUDIT_MD = ROOT / "docs" / "bdiff_audit.md"

COLUMNS = {"Année": "year", "Numéro": "fire_id", "Département": "department", "Code INSEE": "insee",
           "Nom de la commune": "commune", "Date de première alerte": "alert_local",
           "Surface parcourue (m2)": "area_m2"}
NOTE_RE = re.compile(r"^(\d{4})\s*-\s*(\w{2,3})\s*:\s*$")


@dataclass
class BdiffExport:
    events: pd.DataFrame                       # standard columns, one row per fire
    raw: pd.DataFrame                          # every original column, for the audit only
    criteria: list[str] = field(default_factory=list)
    notes: list[tuple[int, str, str]] = field(default_factory=list)  # (year, department, text)
    files: list[str] = field(default_factory=list)
    duplicates_removed: int = 0


def _number(s: pd.Series) -> pd.Series:
    """French number format: comma decimal, spaces (including non-breaking) as thousands separator."""
    cleaned = s.astype("string").str.replace("[\\s\u00a0\u202f]", "", regex=True).str.replace(",", ".")
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_one(text: str, name: str) -> tuple[pd.DataFrame, list[str], list[tuple[int, str, str]]]:
    lines = text.splitlines()
    header = next((i for i, ln in enumerate(lines) if ln.startswith("Année;") or ln.startswith('"Année";')), None)
    if header is None:
        raise ValueError(f"{name}: no 'Année;...' header line found, is it a BDIFF fire export?")
    criteria, notes = [], []
    for ln in lines[:header]:
        cells = [c.strip().strip('"') for c in ln.split(";")]
        m = NOTE_RE.match(cells[0])
        if m and len(cells) > 1:
            notes.append((int(m.group(1)), m.group(2).zfill(2), cells[1]))
        elif cells[0].startswith("Critères"):
            criteria += [c for c in cells[1:] if c]
    df = pd.read_csv(io.StringIO("\n".join(lines[header:])), sep=";", dtype=str, keep_default_na=False,
                     na_values=[""])
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: columns {sorted(missing)} not found. Columns: {list(df.columns)}")
    return df, criteria, notes


def read_exports(path: Path) -> BdiffExport:
    """Read one export (.zip or .csv) or a folder of exports. Overlapping exports are de-duplicated."""
    path = Path(path)
    files = sorted(f for f in path.rglob("*") if f.suffix.lower() in (".zip", ".csv")) if path.is_dir() else [path]
    texts = []
    for f in files:
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                texts += [(f"{f.name}/{n}", z.read(n)) for n in z.namelist() if n.lower().endswith(".csv")]
        else:
            texts.append((f.name, f.read_bytes()))
    if not texts:
        raise FileNotFoundError(f"No BDIFF .zip or .csv export found in {path}")

    frames, criteria, notes = [], [], []
    for name, blob in texts:
        text = blob.decode("utf-8-sig") if _is_utf8(blob) else blob.decode("cp1252")
        df, crit, nts = _parse_one(text, name)
        frames.append(df)
        criteria.append(f"{name}: " + " | ".join(crit))
        notes += nts
    stacked = pd.concat(frames, ignore_index=True)
    raw = stacked.drop_duplicates(subset=["Année", "Numéro"]).reset_index(drop=True)

    ev = raw[list(COLUMNS)].rename(columns=COLUMNS)
    ev["year"] = pd.to_numeric(ev["year"], errors="coerce").astype("Int64")
    ev["department"] = ev["department"].str.strip().str.upper().str.zfill(2)
    ev["insee"] = ev["insee"].str.strip().str.upper().str.zfill(5)
    iso = pd.to_datetime(ev["alert_local"], format="ISO8601", errors="coerce")
    ev["alert_local"] = iso.fillna(pd.to_datetime(ev["alert_local"], format="%d/%m/%Y %H:%M", errors="coerce"))
    ev["area_ha"] = _number(ev.pop("area_m2")) / 10_000
    ev = ev.dropna(subset=["year", "department"]).reset_index(drop=True)
    return BdiffExport(events=ev, raw=raw, criteria=criteria, notes=sorted(set(notes)), files=[n for n, _ in texts],
                       duplicates_removed=len(stacked) - len(raw))


def _is_utf8(blob: bytes) -> bool:
    try:
        blob.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def department_year_summary(events: pd.DataFrame, notes: list[tuple[int, str, str]] | None = None) -> pd.DataFrame:
    """Number of fires and burned area per (department, year).

    Every department present in the file gets a row for every year of the period: 0 means "no fire reported".
    Department-years named in a source note (lost or unavailable data) get status "no data" and empty values.
    """
    years = range(int(events["year"].min()), int(events["year"].max()) + 1)
    grid = pd.MultiIndex.from_product([sorted(events["department"].unique()), years], names=["department", "year"])
    agg = events.groupby(["department", "year"]).agg(n_fires=("year", "size"), burned_area_ha=("area_ha", "sum"))
    out = agg.reindex(grid, fill_value=0).reset_index()
    out["year"] = out["year"].astype(int)
    out["status"] = "reported"
    for year, dept, _ in notes or []:
        sel = (out["department"] == dept) & (out["year"] == year)
        if sel.any() and (out.loc[sel, "n_fires"] == 0).all():
            out.loc[sel, ["n_fires", "burned_area_ha"]] = None
            out.loc[sel, "status"] = "no data (source note)"
    out["burned_area_ha"] = out["burned_area_ha"].astype(float).round(2)
    out["n_fires"] = out["n_fires"].astype("Int64")
    return out


def load_summary(path: Path = SUMMARY_CSV) -> pd.DataFrame | None:
    """Committed department x year summary, or None if it has not been built."""
    if not Path(path).exists():
        return None
    return pd.read_csv(path, dtype={"department": str}).assign(n_fires=lambda d: d["n_fires"].astype("Int64"))


def load_meta(path: Path = META_JSON) -> dict | None:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def _audit_markdown(exp: BdiffExport, summary: pd.DataFrame, meta: dict) -> str:
    ev, raw = exp.events, exp.raw
    missing = (raw.isna().mean() * 100).round(1)
    columns = "\n".join(f"| `{c}` | {missing[c]} % |" for c in raw.columns)
    per_year = ev.groupby("year").agg(fires=("year", "size"), departments=("department", "nunique"))
    years_table = "\n".join(f"| {y} | {row.fires} | {row.departments} |" for y, row in per_year.iterrows())
    notes = "\n".join(f"  - {y}, department {d}: {t}" for y, d, t in exp.notes) or "  - none"
    criteria = "\n".join(f"  - {c}" for c in exp.criteria)
    no_data = summary[summary["status"] != "reported"]
    optional = "".join(f"- `{c}` is empty for {missing[c]} % of fires.\n" for c in ("Nature", "Nombre de décès") if c in missing)
    return f"""# BDIFF audit

Generated by `python -m src.history.bdiff` on {meta['generated_utc'][:16]} UTC from the raw exports in
`data/raw/bdiff/` (not in Git). Every number below is computed from the files; nothing is typed by hand.

## Source
- Site: https://bdiff.agriculture.gouv.fr (Ministère de l'Agriculture et de la Souveraineté alimentaire, built and hosted by IGN).
- Files read: {len(exp.files)} export(s): {", ".join(f"`{f}`" for f in exp.files)}.
- Export criteria, as written in the files:
{criteria}
- The exports contain forest fires only (criterion "Type de feu : F"). BDIFF defines a forest fire as a fire that
  starts in, or spreads into, forest or wooded land; around the Mediterranean, maquis and garrigue fires count as forest fires
  (`Définitions.pdf`, shipped with each export).
- The site limits one export to 30 000 rows, so the period was exported in several parts and merged
  (duplicates on `Année` + `Numéro` removed: {meta['duplicates_removed']}).

## Content
- Rows (fires): **{len(ev)}**, years **{meta['year_min']}–{meta['year_max']}**, departments **{ev['department'].nunique()}**, communes **{ev['insee'].nunique()}**.
- Departments present: {", ".join(sorted(ev['department'].unique()))}.
- Departments of the base map with **no record at all**: {", ".join(meta['departments_without_record']) or "none"}.
  Absence of records is not absence of fire risk.
- Geographic level: **commune** (`Code INSEE`, `Nom de la commune`) and department. **No coordinates** are present in the export
  (no latitude, longitude or geometry column). No point location is derived.
- Time: `Date de première alerte` = date and time the alert reached the CODIS (fire and rescue operations centre). The time zone is
  **not stated** in the export or the definitions; it is kept as local time.
- Burned area: `Surface parcourue (m2)` = total area burned during the fire, whatever the vegetation (`Définitions.pdf`).
  Converted to hectares (÷ 10 000). Min {meta['area_ha_min']} ha, median {meta['area_ha_median']} ha, max {meta['area_ha_max']} ha.
  It is estimated or measured (`Précision des surfaces`), mostly not stated.
- The breakdown of the area by vegetation type changed in 2023 (new form): older and newer fires use different columns.
  The files warn that "some data are associated with the old version of the fire form".
- Source notes found in the files (data gaps):
{notes}
  These department-years are marked `no data (source note)` in the summary instead of 0
  ({len(no_data)} department-year(s)).

### Fires per year
The number of departments reporting at least one fire grows over the period. Whether this reflects more complete
reporting or more fires outside the usual areas cannot be told from the data; rankings built on counts inherit it.

| year | fires | departments with at least one fire |
|---|---|---|
{years_table}

### Columns and share of empty values
| column | empty |
|---|---|
{columns}

## Licence (read on 2026-12-17)
- The data.gouv.fr page of the dataset states **Licence Ouverte / Open Licence 2.0** (file covering 2006–2022).
- The legal notice shipped **with the exports used here** (`Mention légales.pdf`, section 7) states other terms:
  reuse without sale or fees, no modification or alteration, explicit citation of http://bdiff.agriculture.gouv.fr,
  "reproduction rights are reserved and strictly limited", no commercial or advertising use.
- The two texts **do not match**. Status: to confirm with the producer before any redistribution. This project keeps
  the raw exports out of Git and only commits a department x year count summary, citing the source.

## Limits
- Declared past events only: not a forecast, not a hazard map. A department or commune without events is a non-observation,
  not a zone without risk.
- Reporting practices may differ between departments and years; this is not quantified here.
- Overseas: {", ".join(d for d in sorted(ev['department'].unique()) if len(d) == 3)} present; French Guiana (973) absent from these exports.
{optional}- Department summary: `data/reference/bdiff_department_year.csv` (committed, small). Commune-level data stay in `data/raw/`.
"""


def build(raw_dir: Path, map_departments: list[str] | None = None) -> dict:
    exp = read_exports(raw_dir)
    summary = department_year_summary(exp.events, exp.notes)
    REFERENCE.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False)
    present = set(exp.events["department"])
    meta = {
        "source": "BDIFF, bdiff.agriculture.gouv.fr", "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": exp.files, "criteria": exp.criteria, "notes": [list(n) for n in exp.notes],
        "n_fires": int(len(exp.events)), "year_min": int(exp.events["year"].min()), "year_max": int(exp.events["year"].max()),
        "duplicates_removed": exp.duplicates_removed,
        "departments": sorted(present),
        "departments_without_record": sorted(set(map_departments or []) - present),
        "area_ha_min": round(float(exp.events["area_ha"].min()), 4),
        "area_ha_median": round(float(exp.events["area_ha"].median()), 2),
        "area_ha_max": round(float(exp.events["area_ha"].max()), 1),
        "spatial_unit": "department (from commune INSEE codes)", "coordinates": "none in the source",
    }
    META_JSON.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    AUDIT_MD.write_text(_audit_markdown(exp, summary, meta), encoding="utf-8")
    return meta


def _map_departments() -> list[str]:
    geo = REFERENCE / "departements-avec-outre-mer.geojson"
    if not geo.exists():
        return []
    return [f["properties"]["code"] for f in json.loads(geo.read_text(encoding="utf-8"))["features"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "bdiff")
    meta = build(ap.parse_args().raw, _map_departments())
    print(f"{meta['n_fires']} fires, {meta['year_min']}-{meta['year_max']}, {len(meta['departments'])} departments")
    print(f"Wrote {SUMMARY_CSV.relative_to(ROOT)}, {META_JSON.relative_to(ROOT)}, {AUDIT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
