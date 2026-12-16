# Contribuer

## Mise en route
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt            # tout le monde
    pip install -r requirements-detection.txt  # A uniquement
    pip install -r requirements-app.txt        # A et B
    python -m pytest

## Branches
`main` (protégée), `feat/detection-app` (A), `feat/spread-data` (B).
Commits petits, messages clairs. PR vers `main`, relue par l'autre personne, tests verts.

## Fichiers partagés
Seul `src/contracts.py` est commun. Le modifier demande une PR annoncée à l'équipe.
Les signatures de `predict()`, `simulate()` et `load_local_inputs()` ne changent pas sans accord.
Voir `TEAM.md` pour qui possède quoi.

## Qualité
- `tests/test_contracts.py` doit rester vert sur toutes les branches.
- Heures en UTC, CRS du territoire pour tout calcul de distance ou de surface.
- Pas de chiffres inventés dans les rapports, pas de secrets dans Git.
