# Répartition du travail (2 personnes, 2 jours)

Principe : **personne n'attend personne**. Vous ne partagez que `src/contracts.py` et les
signatures des 3 fonctions publiques. Chacun travaille sur ses propres données de test.

| | Personne A : Détection + Application | Personne B : Propagation + Données |
|---|---|---|
| Branche | `feat/detection-app` | `feat/spread-data` |
| Installer | `requirements-detection.txt` puis `requirements-app.txt` | `requirements-app.txt` |
| Dossiers à soi | `src/models/detection/`, `models/detection/`, `configs/`, `app/Home.py`, `app/components/`, `docs/evaluation.md`, `docs/data_catalog.md` | `src/models/spread/`, `src/data/`, `src/features/`, `docs/physics.md` |
| Pages | `01_National_Overview`, `02_Fire_Detection`, `06_Data_and_Methodology` | `03_Fire_Spread_Simulation` |
| Fonction publique | `predict()` | `simulate()` et `load_local_inputs()` |

Pourquoi ce découpage : l'entraînement YOLO tourne en tâche de fond (A est libre pendant ce temps,
il fait l'application). B ne dépend pas de A : il écrit le simulateur ET les chargeurs de données,
donc l'entrée réelle de son modèle est de lui. Tant que les chargeurs ne sont pas prêts, B simule
sur des données synthétiques.

## Personne A : Détection (Model 1) et application
Ordre conseillé :
1. **Tout de suite** : vérifier que `ultralytics` et `torch` s'installent (Python 3.9 : sinon passer à 3.11 ou 3.12 avec pyenv). Télécharger D-Fire (images + labels YOLO), noter licence, taille et classes dans `docs/evaluation.md`.
2. Audit rapide : classes réelles, images sans label, quasi-doublons. Découpage train/val/test sans fuite.
3. **Lancer l'entraînement YOLO11n en tâche de fond** (sous-ensemble si trop long). `runs/` est hors Git.
4. Pendant l'entraînement, construire l'application (rien ne dépend de personne) :
   - `Home.py` et `01_National_Overview.py` : carte de France avec les 7 territoires lus dans `territories.yaml`, disponibilité des couches par territoire, filtres. Aucun territoire codé en dur.
   - `06_Data_and_Methodology.py` et `docs/data_catalog.md` : source, licence, période, résolution, CRS, limites. Remplacer un `unknown` de `data_sources.yaml` seulement après vérification réelle.
5. `predict()` : seuils par classe, sortie via `make_detection()`, `geolocation_status = "unknown"` sans GPS fiable.
6. Évaluation : mAP50, mAP50-95, précision et rappel par classe, matrice de confusion, quelques faux positifs. Aucun chiffre inventé.
7. `02_Fire_Detection.py` : envoi d'image, boîtes, scores, JSON téléchargeable, classes réellement validées affichées.
Livrables : `best.pt`, `docs/evaluation.md`, `docs/data_catalog.md`, pages 01, 02, 06, `Home.py`, `tests/test_detection.py`.

## Personne B : Propagation (Model 2) et données
Ordre conseillé :
1. `synthetic.py` : générateur de `LocalInputs` (forêt, route non combustible, pente, vent). Sert aux tests et à la démo.
2. `physics.py` : ROS = ROS_base x F_fuel x F_wind x F_slope x F_moisture, facteurs bornés (bornes dans `configs/simulation.yaml`, modification à demander à A).
3. `cellular_automaton.py` : états NON_FUEL, UNBURNED, BURNING, BURNED, voisinage 8, vent (direction d'où il vient), pente, humidité.
4. `simulate()` : horizons 1, 3, 6 h, graine fixe, `SimulationResult` avec zones emboîtées.
5. Tests : vent d'ouest pousse le feu vers l'est, zone non combustible jamais brûlée, humidité forte ralentit, reproductibilité, +1h inclus dans +3h inclus dans +6h.
6. `03_Fire_Spread_Simulation.py` sur données synthétiques : curseurs vent, humidité, résolution, contour simulé distinct du point observé, surface et direction.
7. Ensuite seulement, les vraies données dans `src/data/` et `src/features/` : météo (Open-Meteo), combustible proxy (ESA WorldCover ou CORINE), relief (DEM ouvert), pente et exposition, vers `load_local_inputs()`. Cache dans `data/interim/`, brut en lecture seule, tests sans réseau.
8. `docs/physics.md` : équations (Fourier, advection-diffusion, Navier-Stokes cités et non résolus).
Livrables : simulateur, page 03, chargeurs testés, `tests/test_spread.py`, `tests/test_data.py`, `docs/physics.md`.

## Règles communes
- Une PR par branche, relue par l'autre, `pytest` vert avant fusion. Pas de push direct sur `main`.
- Ne modifier que ses propres fichiers. Pour un fichier de l'autre ou `src/contracts.py` : PR annoncée.
- Interface de l'application en anglais. Documentation en français ou anglais.
- Sorties : toujours afficher source, date, résolution et limites. Jamais de métrique ou probabilité non validée.
- Pas de données lourdes, de secrets ni de clés API dans Git.

## Calendrier
- **Aujourd'hui (mercredi), à partir de maintenant** : push du socle, chacun crée sa branche, installe son environnement. A lance l'entraînement dans l'heure. B vise un simulateur qui tourne sur données synthétiques avant ce soir, puis la page 03 si possible.
- **Jeudi matin** : A termine `predict()`, l'évaluation et la page 02. B branche les vraies données et finalise la page 03.
- **Jeudi après-midi** : intégration (page 03 sur vraies données, détection vers point de départ confirmé par l'utilisateur), README, captures, vérification des licences.
- Model 3 et Exposure : extensions, seulement si tout le reste est fini.

## Intégration finale
- `load_local_inputs()` vers `simulate()` : sélection d'un point sur la page 03.
- Détection vers simulation : le point est confirmé ou saisi par l'utilisateur, jamais déduit d'une image sans GPS fiable.
