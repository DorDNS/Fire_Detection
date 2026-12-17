import zipfile

import pandas as pd
import pytest

from src.history import bdiff

HEADER = ('Année;Numéro;Département;"Code INSEE";"Nom de la commune";"Date de première alerte";'
          '"Surface parcourue (m2)";"Surface forêt (m2)";Nature')
PREAMBLE = ['"Certaines données sont associées à l\'ancienne version du formulaire incendie."',
            '"Nombre d\'incendies suivant les critères de sélection : 4"',
            '"Critères de sélection =>";"Date de première alerte, de : 2010-01-01 00:00:00";"Type de feu : F"']
ROWS_A = ['2010;1;"33";"33063";"Bordeaux";"2010-07-14 15:00:00";"12\u00a0500,5";;""',
          '2010;2;"2A";"2A004";"Ajaccio";"2010-08-01 12:00:00";100;;"Accidentelle"',
          '2012;3;"33";"33063";"Bordeaux";"2012-03-02 09:30:00";20000;;""']
ROWS_B = ['2012;3;"33";"33063";"Bordeaux";"2012-03-02 09:30:00";20000;;""',
          '2012;4;"974";"97413";"Saint-Leu";"02/01/2012 05:53";2000;;""']


def _export(folder, name, rows, notes=()):
    notes_lines = ['"A noter :"'] + [f'"{y} - {d} : ";"{t}"' for y, d, t in notes] if notes else []
    text = "\n".join(PREAMBLE + notes_lines + [HEADER] + rows)
    with zipfile.ZipFile(folder / name, "w") as z:
        z.writestr("Incendies.csv", text.encode("utf-8"))
        z.writestr("Définitions.pdf", b"%PDF")


@pytest.fixture
def raw(tmp_path):
    _export(tmp_path, "incendies.zip", ROWS_A, notes=[(2011, "33", "Aucune donnée disponible.")])
    _export(tmp_path, "incendies_1.zip", ROWS_B)
    return tmp_path


def test_read_merges_exports_and_removes_overlap(raw):
    exp = bdiff.read_exports(raw)
    ev = exp.events
    assert len(ev) == 4 and exp.duplicates_removed == 1
    assert set(ev["department"]) == {"33", "2A", "974"}
    assert ev.loc[ev.fire_id == "1", "area_ha"].item() == pytest.approx(1.25005)
    assert ev["alert_local"].notna().all()
    assert ev.loc[ev.fire_id == "4", "alert_local"].item() == pd.Timestamp("2012-01-02 05:53")
    assert exp.notes == [(2011, "33", "Aucune donnée disponible.")]
    assert not {"lat", "lon", "latitude", "longitude", "geometry"} & set(ev.columns)


def test_summary_fills_zero_years_and_flags_source_gaps(raw):
    exp = bdiff.read_exports(raw)
    s = bdiff.department_year_summary(exp.events, exp.notes).set_index(["department", "year"])
    assert len(s) == 3 * 3
    assert s.loc[("33", 2010), "n_fires"] == 1 and s.loc[("33", 2012), "burned_area_ha"] == 2.0
    assert s.loc[("2A", 2012), "n_fires"] == 0 and s.loc[("2A", 2012), "status"] == "reported"
    assert pd.isna(s.loc[("33", 2011), "n_fires"]) and s.loc[("33", 2011), "status"] == "no data (source note)"


def test_build_writes_summary_meta_and_audit(raw, tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(bdiff, "REFERENCE", out)
    monkeypatch.setattr(bdiff, "SUMMARY_CSV", out / "s.csv")
    monkeypatch.setattr(bdiff, "META_JSON", out / "m.json")
    monkeypatch.setattr(bdiff, "AUDIT_MD", tmp_path / "audit.md")
    meta = bdiff.build(raw, map_departments=["33", "2A", "974", "973"])
    assert meta["n_fires"] == 4 and meta["departments_without_record"] == ["973"]
    assert bdiff.load_summary(out / "s.csv")["department"].tolist()[0] == "2A"
    audit = (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert "No coordinates" in audit and "do not match" in audit


def test_clear_errors():
    with pytest.raises(FileNotFoundError):
        bdiff.read_exports(bdiff.ROOT / "tests")
    with pytest.raises(ValueError):
        bdiff._parse_one("a;b\n1;2", "x.csv")


def test_committed_summary_is_consistent():
    s = bdiff.load_summary()
    if s is None:
        pytest.skip("summary not built")
    assert set(s["status"]) <= {"reported", "no data (source note)"}
    assert s.groupby("department")["year"].nunique().nunique() == 1
    assert (s["n_fires"].dropna() >= 0).all()


def test_overview_historical_layer_and_susceptibility_page():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    if bdiff.load_summary() is None:
        pytest.skip("summary not built")
    at = AppTest.from_file(str(bdiff.ROOT / "app/pages/01_National_Overview.py"), default_timeout=60).run()
    at.radio(key="bdiff_metric").set_value("Burned area (ha)").run()
    at.slider(key="bdiff_years").set_value((2010, 2012)).run()
    at.selectbox[0].select("COR: Corsica").run()
    assert not at.exception
    assert any("not a forecast" in c.value for c in at.caption)
    at.radio(key="bdiff_view").set_value("Timeline").run()
    at.slider(key="bdiff_year").set_value(2022).run()
    assert not at.exception
    assert any(m.value.startswith("**2022**") for m in at.markdown)
    page4 = AppTest.from_file(str(bdiff.ROOT / "app/pages/04_Ignition_Susceptibility.py"), default_timeout=60).run()
    assert not page4.exception
    assert len(page4.get("deck_gl_json_chart")) == 1  # observed fires only up to the last observed year
    last = page4.slider(key="ign_year").max
    page4.slider(key="ign_year").set_value(last).run()
    assert not page4.exception and any("prediction only" in m.value for m in page4.markdown)
    assert len(page4.get("deck_gl_json_chart")) == 1  # predictions only after the last observed year
    page4.slider(key="ign_year").set_value(page4.slider(key="ign_year").min).run()
    assert not page4.exception and any("fires actually reported" in m.value for m in page4.markdown)
