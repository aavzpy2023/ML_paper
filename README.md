# Spatial Prediction of Potential Dengue Transmission Sources (TSD)

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20%26%20Ensembles-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2.2-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Conda](https://img.shields.io/badge/Environment-Anaconda-44A833?style=for-the-badge&logo=anaconda&logoColor=white)](https://www.anaconda.com/)

</div>

Reproducible machine learning pipeline to train, evaluate, and run spatial predictions of **Transmitting Sources of Dengue (TSD)** at the urban-block level using geographic adjacency and historical entomological surveillance data.

**Associated Manuscript:** *"An application of the Random Forest algorithm to spatially predict potential sources of dengue using geographic and entomological data"* (Vinajera-Zamora et al., 2026 — Preprint)

## Authors & Affiliations

- **Andrey Vinajera-Zamora** — Universidad Tecnológica Metropolitana (UTEM), Santiago, Chile
- **Samuel Montejo-Sánchez** — UTEM, Santiago, Chile
- **Jorge Vergara-Quezada** — UTEM, Santiago, Chile
- **Juan Castillo-Garit** — UTEM, Santiago, Chile
- **Raul Arias-Carrasco** — UTEM, Santiago, Chile

## Overview & Domain Concept

Rather than forecasting aggregate case counts across large regions, this framework introduces **Transmitting Source of Dengue (TSD)** as a localized early-warning signal: an area within a **150-meter radius** with confirmed entomological evidence of *Aedes* mosquitoes (eggs, larvae, or adults).

- **Study Area:** Guáimaro municipality, Camagüey, Cuba (260 urban blocks; ~30 houses per block on average; over 80,000 monthly house inspections managed by the Municipal Center of Sanity and Epidemiology, CSE).
- **Temporal Scope:** Primary dataset spanning **January 2019 – December 2022** (12,512 observations: 70% training up to Dec 31, 2021; 30% testing; monthly 2022 spatial prediction evaluation), plus an external validation dataset from **January 2023 – December 2024** (7,692 initial observations refined to 6,812 after deduplication).
- **Predictor Features (`W_1` ... `W_8`):** Lagged counts of TSD detections across surrounding blocks in cardinal directions (North, South, East, West) up to `w = 8` weeks prior to inspection, scaled via **RobustScaler**.
- **Outlier Detection & Relabeling:** **K-means** clustering (`K = 2`, Silhouette score `~0.62`) with domain and inspection validation to re-label false-negative or misclassified observations, improving mean Precision, Recall, and F1-score by **~25%** over raw labels.
- **Ensemble Architecture:** **Random Forest** base estimators combined via **Bagging** (`bag_clf`), **Pasting** (`pas_clf`), and **AdaBoost** (`adaboost`), unified through a **stacking** ensemble (`bag_clf-pas_clf-adaboost`, Model 15).

> **Note:** Pre-tuned estimators and hyperparameters obtained via `GridSearchCV` (estimators in `[1, 1000]`, leaf constraints in `[1, 8]`) are used in the workflow.

## Key Results Summary

- **Peak Test F1-Score (Relabeled Dataset):** **0.9151** for the `bag_clf-pas_clf-adaboost` stacked ensemble (Precision: `0.9705`, Recall: `0.8657`), outperforming standalone Random Forest (`0.9072`) and original-label counterparts.
- **Multi-Run Stability:** Across 8 test runs, `bag_clf-pas_clf-adaboost` achieved a mean F1-score of **0.9068** (and **0.8064** across 8 runs on the Jan 2023 – Dec 2024 dataset). Across 20 paired runs against standalone Random Forest, Wilcoxon signed-rank testing confirmed a statistically significant advantage (`W = 39.5`, `z = -2.4453`, `p = 0.0143`).
- **2022 Monthly TSD Prediction:** Achieved a mean **Precision of 84.35%** and **Recall of 83.24%** across all 12 months of 2022.

## Prerequisites & Setup

1. Install **Anaconda** or **Miniconda** with Python 3.
2. Activate your environment and navigate to the project directory:

   ```bash
   conda activate <your_environment_name>
   cd /path/to/project
