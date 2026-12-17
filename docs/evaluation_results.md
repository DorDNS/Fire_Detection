# Evaluation results (generated, do not edit by hand)

Split: **test**, 2153 images. Model `yolo11n-1d7de441`. Generated 2026-12-17T08:42:09 UTC.

## Ultralytics validation (mAP computed at very low confidence)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| smoke | 0.696 | 0.633 | 0.691 | 0.416 |
| fire | 0.600 | 0.544 | 0.590 | 0.291 |
| all | 0.648 | 0.588 | 0.641 | 0.353 |

Precision and recall above are taken at the confidence that maximises F1 (chosen by Ultralytics), not at the thresholds used by the app.

## Operating point: confidence >= 0.10

Box level (IoU 0.5), counts and rates:

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| smoke | 855 | 707 | 321 | 0.547 | 0.727 |
| fire | 1076 | 1264 | 441 | 0.460 | 0.709 |

Confusion matrix (rows = truth, columns = prediction):

| | smoke | fire | background |
|---|---|---|---|
| smoke | 855 | 15 | 306 |
| fire | 11 | 1076 | 430 |
| background | 696 | 1249 | 0 |

Image level (is there at least one detection of the class in the image?):

| Class | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| smoke | 944 | 213 | 120 | 876 | 0.816 | 0.887 |
| fire | 701 | 95 | 24 | 1333 | 0.881 | 0.967 |
| any | 1215 | 191 | 97 | 650 | 0.864 | 0.926 |

## Operating point: confidence >= 0.25 (app default)

Box level (IoU 0.5), counts and rates:

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| smoke | 733 | 228 | 443 | 0.763 | 0.623 |
| fire | 813 | 360 | 704 | 0.693 | 0.536 |

Confusion matrix (rows = truth, columns = prediction):

| | smoke | fire | background |
|---|---|---|---|
| smoke | 733 | 5 | 438 |
| fire | 9 | 813 | 695 |
| background | 219 | 355 | 0 |

Image level (is there at least one detection of the class in the image?):

| Class | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| smoke | 789 | 85 | 275 | 1004 | 0.903 | 0.742 |
| fire | 630 | 19 | 95 | 1409 | 0.971 | 0.869 |
| any | 1072 | 62 | 240 | 779 | 0.945 | 0.817 |

## Operating point: confidence >= 0.40

Box level (IoU 0.5), counts and rates:

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| smoke | 626 | 121 | 550 | 0.838 | 0.532 |
| fire | 544 | 101 | 973 | 0.843 | 0.359 |

Confusion matrix (rows = truth, columns = prediction):

| | smoke | fire | background |
|---|---|---|---|
| smoke | 626 | 2 | 548 |
| fire | 6 | 544 | 967 |
| background | 115 | 99 | 0 |

Image level (is there at least one detection of the class in the image?):

| Class | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| smoke | 663 | 48 | 401 | 1041 | 0.932 | 0.623 |
| fire | 463 | 5 | 262 | 1423 | 0.989 | 0.639 |
| any | 904 | 31 | 408 | 810 | 0.967 | 0.689 |

## Operating point: confidence >= 0.50

Box level (IoU 0.5), counts and rates:

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| smoke | 539 | 71 | 637 | 0.884 | 0.458 |
| fire | 381 | 45 | 1136 | 0.894 | 0.251 |

Confusion matrix (rows = truth, columns = prediction):

| | smoke | fire | background |
|---|---|---|---|
| smoke | 539 | 1 | 636 |
| fire | 5 | 381 | 1131 |
| background | 66 | 44 | 0 |

Image level (is there at least one detection of the class in the image?):

| Class | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| smoke | 562 | 26 | 502 | 1063 | 0.956 | 0.528 |
| fire | 340 | 1 | 385 | 1427 | 0.997 | 0.469 |
| any | 764 | 13 | 548 | 828 | 0.983 | 0.582 |

## Limits

- Evaluated on the test split built by prepare_dataset.py: near-duplicate frames are kept in the same split, but the grouping is a thumbnail heuristic and some leakage may remain.
- D-Fire only: web and surveillance images, not representative of French landscapes or of a given camera.
- Training used a reduced subset (epochs completed: unknown, image size 416); the training curve had not converged, so a longer run could do better.
- Operating-point tables use greedy IoU 0.5 matching; mAP uses the Ultralytics protocol. The two are not identical.
