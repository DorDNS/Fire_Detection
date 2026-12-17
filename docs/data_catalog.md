# Catalogue des données

Maintenu par A. Source de vérité structurée : `configs/datasets_used.yaml` (affichée dans la page 06). Les licences notées ici sont celles lues sur les pages sources le 2026-12-17, pas celles d'un fichier LICENSE vérifié. Rien n'est marqué comme vérifié sans lecture réelle.

## Jeux de données et ressources utilisés

| Identifiant | Ressource | Producteur | Licence lue | Téléchargé | Usage | Limites |
|---|---|---|---|---|---|---|
| `d_fire` | D-Fire, images et étiquettes | Gaia (gaiasd/DFireDataset) | Aucun nom de licence sur la page du dépôt. Les images restent soumises aux conditions de leurs fournisseurs d'origine (web, caméras de surveillance, jeux publics HPWREN, FESB, FireNet). Le README demande de citer deux articles de Neural Computing and Applications (2022 et 2023). | 2026-12-16 | Entraînement et évaluation du Modèle 1 (classes 0 smoke, 1 fire) | Quasi-doublons entre train et test officiels (découpage regroupé utilisé, voir `docs/evaluation.md`). Pas représentatif des paysages français. Images brutes hors Git. |
| `france_departments` | Contours des départements | gregoiredavid/france-geojson, d'après IGN Admin Express COG 2018 et INSEE | Licence ouverte (Etalab), d'après le README qui renvoie aux conditions d'Admin Express. Pas de fichier LICENSE vu sur la page. | 2026-12-16 | Carte de la vue nationale (copie simplifiée pour l'affichage) | Contours de 2018, niveau département, collectivités d'outre-mer non incluses. Ne jamais mesurer avec la copie simplifiée. |
| `yolo11n_coco` | Poids YOLO11n préentraînés (COCO) | Ultralytics | À vérifier | 2026-12-16 | Point de départ du réglage fin du Modèle 1 | Nos poids sont un dérivé : vérifier la licence avant toute publication ailleurs. |
| `roboflow_dfire_train` | Modèle hébergé dfire-train-kidwv/1 (moteur de comparaison facultatif) | Roboflow Universe, projet fire-train/dfire-train-kidwv | CC BY 4.0, d'après la page du projet | non téléchargé (API hébergée, clé requise) | Comparaison uniquement, ce n'est pas le modèle du projet | Poids indisponibles, données et protocole de métriques inconnus, images envoyées à un tiers, probablement entraîné sur des images D-Fire. |
| `openstreetmap_overpass` | Casernes, routes et caméras de surveillance OpenStreetMap (API Overpass) | Contributeurs OpenStreetMap | ODbL, lue sur la page copyright d'OSM (mention de la source et de la licence obligatoire) | à la demande (page 05), cache dans `data/interim/` | Estimation de la réponse des secours : casernes, réseau routier pour les temps de trajet, caméras comme simple indicateur de présence | Données bénévoles, casernes ou routes possiblement absentes, sens uniques et délais aux carrefours ignorés. Le serveur Overpass public décourage les applications qui ne font que consommer des données OSM : requêtes uniques, mises en cache et limitées en taille. Le jeu data.gouv.fr « Caméras de surveillance en France » est un extrait de la même source, décrit comme très incomplet : non téléchargé, et ce ne sont pas des caméras de détection d'incendie. |
| `insee_filosofi_200m` | Population au carreau de 200 m (Filosofi 2021) | INSEE | Non indiquée sur la page de téléchargement (à vérifier avant toute redistribution) | à la main, dans `data/raw/insee/` (hors Git) | Habitants résidents dans la zone simulée (page 05) | Résidents de 2021, pas les personnes présentes. Carreaux imputés = estimations. Densité supposée uniforme dans un carreau. |
| `gbif_occurrences` | Observations d'animaux (GBIF, CC0 et CC BY uniquement) | GBIF et ses producteurs de données | Par enregistrement : CC0, CC BY ou CC BY NC (seuls CC0 et CC BY demandés) | à la demande (page 05), cache dans `data/interim/` | Liste des espèces animales observées dans la zone simulée | Une observation n'est pas un effectif. L'échantillonnage suit les lieux fréquentés par les observateurs. Ne mesure pas les animaux touchés. |

## Données prévues pour le modèle de propagation (non vérifiées)

Météo (Open-Meteo, réanalyse ERA5), occupation du sol comme proxy du combustible (ESA WorldCover), relief (MNT ouvert à choisir). Leurs licences, résolutions et disponibilités par territoire sont marquées `unknown` ou `to verify` dans `configs/data_sources.yaml` tant que personne ne les a vérifiées. Elles sont de la responsabilité de B.

## Règles
- Un `unknown` ne devient `verified` qu'après un téléchargement et un contrôle réels.
- Aucune donnée lourde, clé d'API ni secret dans Git. Les fichiers bruts ne sont jamais modifiés.
- Fichier de référence des contours : `data/reference/SOURCES.md`.
