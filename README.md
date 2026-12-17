# Plateforme de détection et d'estimation de propagation des feux de forêt (prototype France)

Prototype académique pour la France (métropole, Corse, outre-mer). **Ce n'est pas un outil d'alerte officiel** et il ne doit pas servir à des décisions de secours. Interface de l'application en anglais, documentation en français.

## Ce que fait le projet

| Bloc | Rôle | État |
|---|---|---|
| Modèle 1, détection | Boîtes feu et fumée dans une image (YOLO11n, classes `smoke` et `fire`) | Entraîné et évalué, voir `docs/evaluation.md` |
| Modèle 2, propagation | Automate cellulaire simplifié, zones à +1, +3 et +6 h depuis un point confirmé | Développé sur la branche `feat/spread-data` (voir `TEAM.md`) |
| Vue nationale | Carte des 101 départements et des 7 territoires, disponibilité des données, couche des feux historiques (BDIFF) | Page 01 |
| Données et méthode | Sources, licences, protocole d'évaluation, limites | Page 06 |
| Modèle 3, susceptibilité | Classement relatif des départements par fréquence historique (BDIFF), validation temporelle | Page 04, extension expérimentale |
| Exposition | Extension facultative | Non démarrée |

Les chiffres de performance ne sont pas recopiés ici : ils sont générés dans `docs/evaluation_results.md` et `models/detection/metrics.json`.

## Installation

Python 3.9 ou plus récent.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt             # noyau
    pip install -r requirements-detection.txt   # détection (ultralytics, torch)
    pip install -r requirements-app.txt         # application Streamlit
    python -m pytest

Toujours lancer les outils avec `python -m` (`python -m pytest`, `python -m streamlit`) : les commandes nues peuvent pointer vers un autre Python que celui du `.venv`.

## Lancer l'application

    python -m streamlit run app/Home.py

Pages : 01 National Overview, 02 Fire Detection, 06 Data and Methodology (la page 03 de propagation arrive avec la branche de B).

## Chaîne de détection

Les images ne sont pas dans Git. Télécharger D-Fire (liens dans le README officiel : https://github.com/gaiasd/DFireDataset) et placer le contenu dans `data/raw/dfire/{train,test}/{images,labels}`.

    python -m src.models.detection.prepare_dataset --max-per-group 2 --train-max 6000   # découpage sans fuite
    python -m src.models.detection.train --speed-test      # mesure de vitesse avant le vrai entraînement
    python -m src.models.detection.train                    # entraînement (plusieurs heures sur MPS)
    python -m src.models.detection.evaluate                 # évaluation sur le split test
    python -m src.models.detection.predict chemin/image.jpg # détection sur une image

Les poids `models/detection/best.pt` sont suivis par Git (quelques Mo). Des poids sans `train_info.json` sont considérés comme non validés et l'application l'affiche.

## Détection sur vidéo

La page 02 accepte un fichier vidéo ou un lien YouTube (une image analysée toutes les N secondes, durée limitée à 15 minutes, pas de playlist ni de direct). Pour les liens YouTube, installer l'outil externe `yt-dlp` (il demande Python 3.10 ou plus, d'où l'appel comme programme séparé) :

    brew install yt-dlp        # macOS, ou: pip install -U yt-dlp sur un Python récent

Après l'analyse, la page peut produire une vidéo avec les cadres de détection (sans le son). Les cadres viennent des images analysées uniquement et sont maintenus pendant l'intervalle d'analyse, ce qui est indiqué à l'écran. Pour un fichier lisible dans un navigateur, installer `ffmpeg` (`brew install ffmpeg`, ou `pip install imageio-ffmpeg`).

Le téléchargement peut être limité par les conditions de YouTube ou par les droits de la vidéo : n'analyser que des vidéos que l'on a le droit d'utiliser. Les fichiers sont temporaires et ne vont jamais dans Git.

## Outils externes (facultatifs, hors pip)

Ces programmes ne sont pas des dépendances Python : l'application fonctionne sans eux, et les fonctions concernées affichent un message clair s'ils manquent.

| Outil | Sert à | Installation (macOS) |
|---|---|---|
| `yt-dlp` | Télécharger une vidéo depuis un lien YouTube | `brew install yt-dlp` |
| `ffmpeg` | Produire la vidéo avec cadres lisible dans un navigateur, et de meilleures vidéos YouTube | `brew install ffmpeg` |

## Moteur Roboflow (facultatif, comparaison seulement)

Un modèle hébergé peut être interrogé pour comparaison. Ce n'est pas le modèle du projet (poids indisponibles, données inconnues, image envoyée à un tiers).

    pip install -r requirements-roboflow.txt
    export ROBOFLOW_API_KEY="..."      # variable d'environnement uniquement, jamais dans Git
    python -m src.models.detection.roboflow_engine chemin/image.jpg --out annotee.jpg

## Historique des incendies (BDIFF) et Modèle 3

1. Sur https://bdiff.agriculture.gouv.fr/incendies, filtrer par dates et cliquer sur **CSV** (30 000 lignes au plus par export : exporter plusieurs périodes, par exemple 2006–2012, 2013–2019, 2020–2025).
2. Déposer les zip tels quels dans `data/raw/bdiff/` (ignoré par Git).
3. Construire la synthèse par département et année, l'audit, puis la baseline :
   ```
   python -m src.history.bdiff
   python -m src.models.ignition.train
   ```
   Fichiers produits et versionnés : `data/reference/bdiff_department_year.csv`, `data/reference/bdiff_meta.json`,
   `data/reference/ignition_baseline.json`, `docs/bdiff_audit.md`, `docs/ignition_evaluation.md`.

## Règles de ce dépôt

- Aucune donnée lourde ni secret dans Git (`data/raw`, `data/interim`, `data/processed` et `runs/` sont ignorés). Fichier `.env.example` fourni sans clé.
- Les fichiers de données d'origine ne sont jamais modifiés.
- Une détection d'image n'est pas une position de feu : un point de départ de simulation doit être confirmé par l'utilisateur.
- Aucun territoire codé en dur : tout vient de `configs/territories.yaml`, chaque territoire a son CRS projeté.
- Aucune métrique saisie à la main dans un rapport.

## Documentation

- `docs/evaluation.md` : évaluation du détecteur, analyse des erreurs, limites.
- `docs/evaluation_results.md` : tableaux générés.
- `docs/data_catalog.md` et `configs/datasets_used.yaml` : sources et licences lues.
- `docs/bdiff_audit.md` : audit de la BDIFF (généré). `docs/ignition_evaluation.md` : évaluation de la susceptibilité relative (générée).
- `TEAM.md` : répartition du travail. `CONTRIBUTING.md` : workflow Git.

## Licences et citations

La licence de D-Fire n'est pas nommée sur la page du dépôt : les images restent soumises aux conditions de leurs fournisseurs d'origine, et le README du jeu demande de citer ses articles. Voir `docs/data_catalog.md` avant toute redistribution.

## Captures d'écran

À ajouter après la validation visuelle des pages (non fournies automatiquement).
