# Home Credit Default Risk — Leak-free Binary Classification Pipeline

Data Science (Fall 2026) group project · Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud

Predict whether a loan applicant with little or no credit-bureau history will have **payment difficulties**
(`TARGET = 1`) or **repay on time** (`TARGET = 0`), using the 307,511 × 122 `application_train.csv` table.
The project covers all six lifecycle phases in executed Jupyter notebooks, with every fitted transformation
kept inside cross-validation folds so that **no information leaks from validation/test data into training**.

## Final leaderboard (held-out test split, 46,127 applicants)

|   Rank | Model                                           | ROC-AUC CV (mean ± std)   |   ROC-AUC Test | P/R/F1 @0.50          |   Tuned thr | P/R/F1 @tuned         |   Log-Loss |   Brier |   PR-AUC Test |
|-------:|:------------------------------------------------|:--------------------------|---------------:|:----------------------|------------:|:----------------------|-----------:|--------:|--------------:|
|      1 | LightGBM (gradient boosting)                    | 0.7676 ± 0.0056           |         0.7723 | 0.591 / 0.025 / 0.048 |       0.139 | 0.241 / 0.472 / 0.319 |     0.2418 |  0.0669 |        0.2618 |
|      2 | LogReg - L2 (Ridge), tuned C                    | 0.7496 ± 0.0063           |         0.7545 | 0.163 / 0.687 / 0.263 |       0.648 | 0.230 / 0.454 / 0.306 |     0.5894 |  0.2018 |        0.2377 |
|      3 | Random Forest (bagging)                         | 0.7482 ± 0.0062           |         0.7544 | 0.194 / 0.572 / 0.290 |       0.579 | 0.240 / 0.418 / 0.305 |     0.5022 |  0.1633 |        0.2381 |
|      4 | LogReg - L2 + RandomUnderSampler                | 0.7486 ± 0.0060           |         0.7531 | 0.162 / 0.687 / 0.262 |       0.67  | 0.240 / 0.410 / 0.303 |     0.5909 |  0.2024 |        0.2361 |
|      5 | LogReg - L1 (Lasso), tuned C                    | 0.7487 ± 0.0061           |         0.753  | 0.162 / 0.684 / 0.262 |       0.622 | 0.214 / 0.486 / 0.297 |     0.5911 |  0.2024 |        0.2359 |
|      6 | LogReg - vanilla MLE + class_weight=balanced    | 0.7482 ± 0.0064           |         0.7523 | 0.162 / 0.679 / 0.262 |       0.648 | 0.229 / 0.445 / 0.302 |     0.5892 |  0.2014 |        0.2338 |
|      7 | OLS Linear Regression (diagnostic)              | 0.7467 ± 0.0061           |         0.7522 | 0.000 / 0.000 / 0.000 |       0.157 | 0.234 / 0.421 / 0.301 |     0.2706 |  0.0689 |        0.2339 |
|      8 | LogReg - vanilla MLE (no penalty, no weighting) | 0.7476 ± 0.0067           |         0.7513 | 0.556 / 0.012 / 0.024 |       0.149 | 0.237 / 0.415 / 0.302 |     0.2482 |  0.0682 |        0.2347 |
|      9 | LogReg - L2 + SMOTE                             | 0.7432 ± 0.0053           |         0.7475 | 0.163 / 0.660 / 0.262 |       0.661 | 0.229 / 0.449 / 0.303 |     0.5776 |  0.1967 |        0.2326 |
|     10 | Decision Tree (depth-constrained)               | 0.7225 ± 0.0059           |         0.7299 | 0.155 / 0.674 / 0.252 |       0.7   | 0.222 / 0.399 / 0.285 |     0.6051 |  0.2083 |        0.1984 |

*ROC-AUC CV = 5-fold stratified CV on the 70 % training split (mean ± std). P/R/F1 are for class 1 (default) at
threshold 0.50 and at the F1-optimal threshold tuned on the validation split. Log-loss and Brier measure calibration.*

## Repository structure

```
.
├── notebooks/
│   ├── 01_data_cleaning.ipynb                  Phase 1 – audit, taxonomy of nulls, anomalies, outliers, split, exports
│   ├── 02_eda_statistical_testing.ipynb        Phase 2 – imbalance maths, KDEs, Mann-Whitney, chi², correlation/VIF
│   ├── 03_feature_engineering_imbalance.ipynb  Phase 3 – 16 domain features, ColumnTransformer, target encoding, SMOTE vs weights
│   ├── 04_classification_modeling.ipynb        Phase 4 – OLS diagnostic, vanilla/L2/L1 logistic, tree, forest, LightGBM, 5-fold CV
│   ├── 05_evaluation_explainability.ipynb      Phase 5 – leaderboard, ROC/PR, calibration, thresholds, odds ratios, error analysis
│   └── 06_documentation_report.ipynb           Phase 6 – submission check, builds the PDF report, viva notes
├── src/
│   ├── config.py          paths, seeds, thresholds
│   ├── data_cleaning.py   shape checks, missing taxonomy, stateless cleaning, split, WinsorLog1p
│   ├── features.py        domain features, FrequencyEncoder, build_preprocessor (ColumnTransformer)
│   ├── models.py          end-to-end imblearn pipelines + model zoo + OLS wrapper
│   ├── evaluation.py      CV, threshold tuning, leaderboard rows, ROC/PR/calibration plots
│   ├── utils.py           figure/table saving, [KPI] logging
│   └── report.py          builds reports/Home_Credit_Default_Risk_Report.pdf
├── dashboard/app.py       Streamlit dashboard that renders any uploaded notebook
├── reports/               PDF report, figures/, tables/, leaderboard.md, metrics.json, submission.csv
├── slides/                viva presentation outline
├── data/                  (git-ignored) raw/ and processed/
├── models/                (git-ignored) fitted pipelines (.joblib)
└── requirements.txt       pinned versions
```

## Setup

```bash
git clone <your-repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # Python 3.11+ (developed on 3.13)
```

## Dataset download step

The raw CSVs are **not** committed (`data/` is in `.gitignore`).

1. Download `home-credit-default-risk.zip` from **Google Classroom** (the only allowed source).
2. Extract `application_train.csv`, `application_test.csv` and `HomeCredit_columns_description.csv` into `data/raw/`.
3. Notebook 01 verifies the shapes: `application_train.csv` = 307,511 × 122, `application_test.csv` = 48,744 × 121.

The cleaned datasets produced by notebook 01/03 (`data/processed/*_clean.csv.gz`, `*_model_ready.parquet`) are
submitted separately on Google Classroom.

## Run

```bash
jupyter lab            # run notebooks 01 → 06 in order (Kernel ▸ Restart & Run All)
```
Approximate run times on a 2-core laptop: 01 ≈ 1 min, 02 ≈ 2 min, 03 ≈ 10 min, 04 ≈ 45 min, 05 ≈ 2 min, 06 ≈ 1 min.
Notebook 06 regenerates the PDF report from the saved figures/tables.

### Dashboard

```bash
streamlit run dashboard/app.py
```
Upload one or more executed notebooks (`.ipynb`) in the sidebar, or tick **Also load project notebooks**.
The dashboard builds its views from the notebook itself:

| View | Source in the notebook |
|---|---|
| KPI cards | output lines of the form `[KPI] name: value` (printed by `src.utils.kpi`) |
| Report | markdown cells + outputs, grouped by `##` section headings, with a section selector |
| Figures | every image output, captioned with its section |
| Tables | every DataFrame/HTML table output, sortable, with CSV download |
| Leaderboard | any table with a ROC-AUC column (falls back to `reports/tables/leaderboard.csv`) |
| Code / Errors | code cells and any error tracebacks |

## Leakage safeguards

* Only row-wise rules (sentinel flag, unit conversion, placeholder codes) are applied before the split.
* Stratified 70/15/15 train/validation/test split **before** any imputer, scaler, encoder or resampler is fitted.
* Drop thresholds, winsor limits, medians, scalers, one-hot levels and target encodings are learned in `fit()` inside each CV fold.
* `TargetEncoder` cross-fits internally; SMOTE / undersampling live inside an `imblearn` pipeline (training folds only).
* Thresholds are tuned on the validation split; the test split is scored once.

## Team & contributions

| Member | Responsibilities |
|---|---|
| Naeem Ul Rehman (23F-0690) | Phase 1 cleaning, Phase 3 feature engineering, `src/` modules |
| Ubaid Ullah (23F-0704) | Phase 2 EDA, Phase 4 modeling, dashboard |
| Both | Phase 5 evaluation, Phase 6 documentation, report, viva |

Commit history is inspected for contributions from every member — commit your own parts from your own GitHub accounts.

### Dashboard design
The Streamlit dashboard uses the *Aurora-Sky* theme (navy / sky blue / white): right-hand control deck, animated hero, phase timeline, glass and bento cards. Styling lives in `dashboard/theme.py` and `dashboard/.streamlit/config.toml`; the analysis logic is unchanged.
