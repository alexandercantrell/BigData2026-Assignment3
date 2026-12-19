# Big Data Analytics 2026 - Assignment 3: Explainable Wine Quality Prediction

## Introduction

For each wine in the test set of the course's Kaggle competition, we predict its quality grade (3 to 8) from 11 physicochemical features, scored with quadratic weighted kappa (QWK). The model also has to be explainable.

The final model is an Explainable Boosting Machine (EBM, no interactions) on alcohol only. Its raw regression score is turned into a grade with one stretch around the mean score, grade = clip(round(c + k(score - c)), 3, 8), where k is chosen on out-of-fold predictions. The stretch fixes the imbalance in grades, since plain rounding almost never predicts the rare grades. The model is then one learned alcohol curve plus the two stretch numbers k and c. An EBM on all 11 features is kept as the second Kaggle submission.

The report is `submission/Asg3_315540011.pdf`.

## Data Source

The data comes from the course's Kaggle competition (`train.csv`, `test.csv`, `sample_submission.csv`) and is not included in this repository. It is based on the UCI Wine Quality dataset (Cortez et al., 2009). Only the provided competition data is used.

## Reproducibility

This repository was built and tested using Python 3.14.6 on Windows 11, using the CPU only. Everything should be run from the repository root.
```bash
#1. Install requirements
pip install -r requirements.txt

#2. Put the competition files in data/ (data/train.csv, data/test.csv, data/sample_submission.csv)

#3. Data checks and Figure 1 (figures/analysis.png)
python analysis.py

#4. Cross-validation of every model and feature set (writes outputs/preds_*.npy and outputs/results.csv)
python experiments.py

#5. Class weighting ablation on alcohol only (writes outputs/results_sqrt.csv and outputs/results_balanced.csv)
python experiments.py --features alcohol --weights sqrt
python experiments.py --features alcohol --weights balanced

#6. Fit the final models on all training data and write the Kaggle submissions
python submission.py --model ebm --features alcohol
python submission.py --model ebm --features all

#7. Explanation figures (figures/ebm_case.png and figures/ebm_curve.png)
python explaination.py
```

`submission.py` needs the out-of-fold predictions from step 4 to fit the stretch, and `explaination.py` needs `outputs/preds_ebm_all.npy` and `outputs/model_ebm_alcohol.pkl`. The fitted models (`outputs/model_*.pkl`) and the result tables are included in the repository. The results files are appended to, so delete them before a full re-run.

The seed is 42 everywhere (`--seed`). Cross-validation is `RepeatedStratifiedKFold` with 5 folds and 3 repeats, so every score is a mean over 15 folds.

## Options

| Script / flag | Default | Effect |
|---|---|---|
| `experiments.py --models` | all 5 | any of `linear`, `tree`, `lightgbm`, `ebm`, `mlp` |
| `experiments.py --features` | all 3 | any of `all` (11 features), `alcohol`, `no_alcohol` |
| `experiments.py --weights {none,sqrt,balanced}` | `none` | sample weight n / (6 x count of the grade), or its square root |
| `experiments.py --folds`, `--repeats` | 5, 3 | cross-validation splits |
| `submission.py --model`, `--features` | `ebm`, `alcohol` | which model to fit and submit |

## Code

| File | What it does |
|---|---|
| `common.py` | holds the models (`MODELS`), the feature sets (`FEATURES`), loading, QWK, and the stretch |
| `analysis.py` | checks for missing values, duplicates, grade balance and train/test shift, ranks the features, and draws `figures/analysis.png` |
| `experiments.py` | runs the cross-validation grid and scores each model with rounding and with the stretch |
| `submission.py` | fits the stretch on the out-of-fold predictions, fits the model on all training data, and saves the submission and the model |
| `explaination.py` | draws the case study of the worst held-out wine (`figures/ebm_case.png`) and the final alcohol curve with its grade boundaries (`figures/ebm_curve.png`) |
| `figures/` | holds the figures generated in code or hand drawn (`framework.png`) |
| `outputs/` | holds the fitted models and the result tables |
| `submission/` | holds the report |

## Results

Cross-validation QWK (mean over 15 folds), rounded vs stretched.

| Model | Features | Rounded | Stretched |
|---|---|---|---|
| Linear | all 11 | 0.2818 | 0.4032 ± 0.0119 |
| Linear | alcohol | 0.2753 | 0.4032 ± 0.0116 |
| Linear | no alcohol | 0.0496 | 0.1273 ± 0.0112 |
| Tree (depth 3) | all 11 | 0.3534 | 0.4196 ± 0.0126 |
| Tree (depth 3) | alcohol | 0.3313 | 0.4209 ± 0.0121 |
| Tree (depth 3) | no alcohol | 0.0594 | 0.1049 ± 0.0156 |
| LightGBM | all 11 | 0.3317 | 0.4145 ± 0.0117 |
| LightGBM | alcohol | 0.3411 | 0.4206 ± 0.0118 |
| LightGBM | no alcohol | 0.0610 | 0.1304 ± 0.0133 |
| EBM | all 11 | 0.3222 | 0.4140 ± 0.0124 |
| **EBM (final)** | **alcohol** | **0.3302** | **0.4203 ± 0.0123** |
| EBM | no alcohol | 0.0552 | 0.1367 ± 0.0136 |
| MLP | all 11 | 0.2743 | 0.3729 ± 0.0129 |
| MLP | alcohol | 0.2995 | 0.4171 ± 0.0105 |
| MLP | no alcohol | 0.0601 | 0.1033 ± 0.0190 |

Class weighting instead of only the stretch, alcohol only, stretched QWK.

| Model | No weights | Square root weights | Balanced weights |
|---|---|---|---|
| Linear | 0.4032 | 0.3997 | 0.3585 |
| Tree (depth 3) | 0.4209 | 0.4172 | 0.3650 |
| LightGBM | 0.4206 | 0.4076 | 0.3268 |
| EBM | 0.4203 | 0.4190 | 0.3731 |
| MLP | 0.4171 | 0.4013 | 0.3614 |

Public Kaggle leaderboard (baselines B1 0.2895, B2 0.3872, B3 0.4364).

| Submission | Public QWK |
|---|---|
| **EBM, all 11 features** | **0.4465** |
| Tree, alcohol | 0.4447 |
| **EBM, alcohol** | **0.4431** |
| Tree, all 11 features | 0.4382 |

Alcohol alone matches all 11 features for every model, and without alcohol every model falls to about 0.10-0.14, so alcohol carries almost all of the signal. The stretch adds 0.04-0.13 over rounding, and adding class weights on top of the stretch did worse in every case. The public board and CV disagree on which feature set is better, but these differences look like noise on a small public split, so both EBMs were kept as the final Kaggle submissions.
