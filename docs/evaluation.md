# Évaluation du détecteur feu et fumée (Modèle 1)

Les chiffres de ce document proviennent de `docs/evaluation_results.md` et `models/detection/metrics.json`, générés par `python -m src.models.detection.evaluate`. En cas d'écart, ces deux fichiers font foi. Les nombres d'images viennent de `data/processed/dfire_small/manifest.json`.

## 1. Ce qui est évalué

Un détecteur YOLO11n à deux classes, `0 = smoke` et `1 = fire`, qui renvoie des boîtes dans l'image. Il ne dit ni où se trouve le feu sur une carte, ni s'il y a vraiment un incendie : il dit seulement qu'une zone de l'image ressemble à de la fumée ou à des flammes. La géolocalisation reste `unknown` sans GPS fiable, et un GPS EXIF désigne la position de l'appareil et non celle du feu.

## 2. Données

- Source : D-Fire (dépôt gaiasd/DFireDataset), images du web, de caméras de surveillance et de jeux tiers, sans géolocalisation. La licence est à vérifier dans le dépôt d'origine avant la livraison.
- Classes : 0 smoke, 1 fire. L'attribution a été déduite des nombres de boîtes par classe, qui correspondent exactement à ceux annoncés par le README du jeu.
- Audit réalisé avant l'entraînement : 26 lignes d'étiquettes invalides (largeur ou hauteur nulle) nettoyées, 3 images écartées car toutes leurs boîtes sont invalides, 1 336 images d'origine tierce (préfixe `PublicDataset`).
- Les fichiers d'origine ne sont jamais modifiés. Le jeu de travail est reconstruit dans `data/processed/` par `prepare_dataset.py`, avec des liens physiques.

## 3. Découpage train, validation, test

Le découpage officiel de D-Fire (train et test) a été écarté. Sur un échantillon de test, environ 74 % des images AoF ont un quasi-doublon dans le train (mesure par miniatures 24 x 24 en niveaux de gris, distance RMS inférieure à 4,0). Évaluer sur ce test aurait donné des résultats gonflés.

À la place, les images sont regroupées par similarité (composantes connexes, 14 385 groupes, le plus grand en contient 279), puis des groupes entiers sont répartis à 80, 10 et 10 % avec la graine 42. Résultat, d'après le manifeste :

| Split | Images | Sans objet | Boîtes smoke | Boîtes fire |
|---|---|---|---|---|
| train (réduit) | 6 000 | 2 492 | 3 694 | 5 155 |
| val | 2 153 | 877 | 1 291 | 1 701 |
| test | 2 153 | 841 | 1 176 | 1 517 |

Le train est limité à 6 000 images (au plus 2 par groupe) pour tenir dans le temps disponible. Val et test n'ont pas été réduits.

Limites de ce découpage : le regroupement est une heuristique sur miniatures, donc des quasi-doublons peuvent encore se trouver de part et d'autre. Le test sert uniquement à l'évaluation finale. Le point de contrôle `best.pt` a été choisi sur la validation, pas sur le test.

## 4. Entraînement

- Modèle de départ `yolo11n.pt` (COCO), 20 époques, image 416 px, lot 16, graine 42, appareil MPS (Apple M1 Pro), Ultralytics 8.4.241.
- Durée relevée dans le journal d'entraînement : environ 5,9 heures. Le cache RAM demandé n'a pas pu être utilisé (mémoire libre insuffisante), ce qui a ralenti les époques.
- L'arrêt anticipé ne s'est jamais déclenché et la courbe de validation montait encore à l'époque 20 : le modèle n'a pas convergé. Une durée d'entraînement plus longue pourrait donner de meilleurs résultats.
- Reproductibilité : le résultat d'un nouvel entraînement ne sera pas identique au bit près (cache RAM et nondéterminisme du GPU).

## 5. Résultats sur le split test

Évaluation sur 2 153 images jamais utilisées pour choisir `best.pt`.

| Classe | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|
| smoke | 0,696 | 0,633 | 0,691 | 0,416 |
| fire | 0,600 | 0,544 | 0,590 | 0,291 |
| toutes | 0,648 | 0,588 | 0,641 | 0,353 |

Les scores de validation de l'entraînement (mAP50 de 0,639) et de test sont proches, ce qui ne montre pas de surapprentissage lié au choix du point de contrôle.

Au seuil de confiance utilisé par l'application (0,25), avec appariement des boîtes à IoU 0,5 :

| Niveau | Classe | Précision | Rappel |
|---|---|---|---|
| Boîte | smoke | 0,763 | 0,623 |
| Boîte | fire | 0,693 | 0,536 |
| Image | smoke | 0,903 | 0,742 |
| Image | fire | 0,971 | 0,869 |

Niveau image : l'image contient-elle au moins une détection de la classe ? Les tableaux complets (seuils 0,10, 0,25, 0,40 et 0,50, matrices de confusion) sont dans `docs/evaluation_results.md`.

## 6. Lecture des résultats

- **L'écart entre le niveau boîte et le niveau image est grand.** Le modèle repère souvent la présence de feu ou de fumée dans l'image, mais ses boîtes ne coïncident pas toujours avec celles de l'annotateur (IoU inférieur à 0,5).
- **Le seuil règle un compromis.** En montant le seuil, la précision augmente et le rappel s'effondre. Au niveau boîte pour le feu, le rappel passe de 0,709 à 0,251 entre les seuils 0,10 et 0,50. Pour un usage d'alerte, on préfère un seuil bas, au prix de fausses alertes à faire confirmer par une personne.
- **Le feu est plus difficile que la fumée en localisation** (mAP50-95 de 0,291 contre 0,416) : les flammes forment souvent des lignes fines ou de petites zones.

## 7. Analyse des erreurs

Basée sur 6 images d'exemples regardées à la main (sur les 30 produites dans `runs/evaluation/examples/`). C'est indicatif et non statistique. Les images d'exemples ne sont pas versionnées.

- **Désaccords de découpage plus que vraies erreurs.** Sur une scène de feu de forêt nocturne, le modèle trace une grande boîte de fumée là où l'annotateur en a tracé plusieurs. Sur un feu en ligne sur un versant, les flammes sont bien trouvées mais les boîtes prédites sont plus grandes que celles de la vérité terrain. Ces cas comptent comme faux positifs et objets manqués au niveau boîte, alors que le phénomène est bien détecté.
- **Faux feu sur un logo rouge** incrusté dans l'image : le modèle confond une couleur et une forme avec des flammes.
- **Fumée peu contrastée manquée**, par exemple une fumée blanche devant un mur rouge, ou une lueur nocturne annotée comme fumée avec une boîte très large.
- **Petits feux de nuit** : détection correcte sur l'exemple observé.

Ce qui n'a pas été mesuré : l'effet du soleil, des nuages, de la poussière, de la brume ou de l'éclairage. Le jeu ne fournit pas de métadonnées de conditions, donc ces causes restent des hypothèses à tester sur un échantillon annoté.

## 8. Comparaison avec un modèle externe

Un moteur Roboflow hébergé (`dfire-train-kidwv/1`) est disponible en option pour comparaison (`roboflow_engine.py`). Ce n'est pas le modèle du projet : poids non téléchargeables, données d'entraînement et protocole d'évaluation inconnus, image envoyée à un tiers. Il a probablement été entraîné sur des images de D-Fire, donc une partie de notre test peut lui être connue, ce qui fausserait une comparaison chiffrée sur ce test.

Un contrôle sur une seule image du test a donné la même fumée détectée, avec des boîtes équivalentes (IoU de 0,931 avec la vérité terrain pour les deux modèles). Une image ne permet aucune conclusion sur la performance globale. Pour une comparaison honnête, il faut un jeu d'images extérieur à D-Fire.

## 9. Limites d'usage

- Entraîné sur des images du web et de caméras de D-Fire, pas sur des paysages français ni sur une caméra donnée. Les performances sur de nouvelles scènes sont inconnues.
- Une absence de détection ne prouve pas l'absence de feu ou de fumée.
- Une détection n'est pas une localisation : sans GPS fiable, aucun point n'est placé sur la carte, et aucune simulation de propagation ne démarre sans confirmation de l'utilisateur.
- Aucune probabilité calibrée : le score de confiance n'est pas une probabilité d'incendie.
- Le modèle n'a pas convergé et n'a vu que 6 000 images d'entraînement.

## 10. Pistes d'amélioration

1. Entraîner plus longtemps, éventuellement avec plus d'images du pool D-Fire et une résolution plus grande.
2. Tester YOLO26n avec les mêmes données et réglages, pour comparer sur le même split test.
3. Constituer un petit jeu d'images françaises, hors D-Fire, annotées à la main, pour mesurer la performance dans le contexte visé.
4. Analyser les erreurs par catégorie sur un échantillon plus grand (nuit, jour, fumée blanche, logos).

## 11. Reproduire

```
python -m src.models.detection.prepare_dataset --max-per-group 2 --train-max 6000
python -m src.models.detection.train
python -m src.models.detection.evaluate
python -m pytest
```
