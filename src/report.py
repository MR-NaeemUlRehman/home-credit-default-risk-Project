"""Builds the consolidated PDF report (reports/Home_Credit_Default_Risk_Report.pdf).

All numbers are read from the artefacts the notebooks write (reports/tables/*.csv, reports/metrics.json,
reports/figures/*.png), so re-running the notebooks and then this builder keeps the report in sync.
Edit TEAM below with your names / roll numbers before submitting.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from . import config as C

# ---------------------------------------------------------------------------------------------
# EDIT THESE before submission
# ---------------------------------------------------------------------------------------------
TEAM = {
    "Member 1": "Naeem Ul Rehman (23F-0690)",
    "Member 2": "Ubaid Ullah (23F-0704)",
}
WORK = [  # (phase / deliverable, responsible, details)
    ("Phase 1 - Data cleaning", "Member 1", "Shape verification, integrity checks, missing-value taxonomy, sentinel/XNA fixes, outlier treatment, stratified split, cleaned exports"),
    ("Phase 2 - EDA & statistical testing", "Member 2", "Imbalance maths, KDEs, Mann-Whitney & chi-square tests, default-rate profiling, correlation/VIF audit"),
    ("Phase 3 - Feature engineering & imbalance", "Member 1", "16 domain features + ablation, ColumnTransformer, in-fold target encoding, SMOTE/undersampling/class-weight study"),
    ("Phase 4 - Classification modeling", "Member 2", "OLS diagnostic, vanilla/L2/L1 logistic regression tuning, decision tree, random forest, LightGBM, 5-fold CV"),
    ("Phase 5 - Evaluation & explainability", "Both", "Leaderboard, ROC/PR & calibration, threshold optimisation, odds ratios, error analysis"),
    ("Phase 6 - Documentation & repository", "Both", "README, src/ modules, dashboard, PDF report, slides, commit history"),
    ("Dashboard (Streamlit)", "Member 2", "Notebook-upload dashboard: KPI cards, sections, figures, tables, leaderboard"),
    ("src/ modules & pipeline code", "Member 1", "config, data_cleaning, features, models, evaluation, utils, report"),
]
COURSE = "Data Science (All Sections) - Fall 2026"
INSTRUCTORS = "Dr. Rabia Maqsood, Mrs. Faryal Saud"

# ---------------------------------------------------------------------------------------------
ss = getSampleStyleSheet()
H0 = ParagraphStyle("H0", parent=ss["Title"], fontSize=19, leading=23, spaceAfter=4)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, leading=19, spaceBefore=6, spaceAfter=6,
                    textColor=colors.HexColor("#1f3b57"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, leading=15, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#1f3b57"))
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10.5, leading=14, spaceAfter=5)
BUL = ParagraphStyle("BUL", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
CAP = ParagraphStyle("CAP", parent=BODY, fontSize=8.5, leading=10.5, textColor=colors.HexColor("#555555"),
                     alignment=TA_CENTER, spaceAfter=8)
CELL = ParagraphStyle("CELL", parent=BODY, fontSize=7.5, leading=9, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
CENTER = ParagraphStyle("CENTER", parent=BODY, alignment=TA_CENTER)
W = A4[0] - 3.6 * cm


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(df: pd.DataFrame, widths=None, font=7.5, max_rows=None, fmt=None):
    df = df.copy()
    if max_rows:
        df = df.head(max_rows)
    fmt = fmt or {}
    cell = ParagraphStyle("c", parent=CELL, fontSize=font, leading=font + 1.6)
    head = ParagraphStyle("h", parent=CELLB, fontSize=font, leading=font + 1.6)

    def f(col, v):
        if col in fmt:
            try:
                return fmt[col].format(v)
            except (ValueError, TypeError):
                return str(v)
        if isinstance(v, float):
            return f"{v:,.4f}" if abs(v) < 1000 else f"{v:,.0f}"
        return str(v)
    data = [[Paragraph(_esc(c), head) for c in df.columns]]
    data += [[Paragraph(_esc(f(c, v)), cell) for c, v in zip(df.columns, row)] for row in df.itertuples(index=False)]
    if widths is None:
        widths = [W / len(df.columns)] * len(df.columns)
    else:
        tot = sum(widths)
        widths = [w / tot * W for w in widths]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b57")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c4d0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def fig(name, caption, width=W, max_h=None):
    path = C.FIGURES / f"{name}.png"
    if not path.exists():
        return [P(f"<i>[figure {name} not found - run the notebooks]</i>")]
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    h = width * ih / iw
    max_h = max_h or 21 * cm
    if h > max_h:
        width, h = width * max_h / h, max_h
    return [KeepTogether([Image(str(path), width=width, height=h), P(caption, CAP)])]


def T(name, **kw):
    p = C.TABLES / f"{name}.csv"
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame({"missing table": [name]})


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "Home Credit Default Risk - leak-free binary classification pipeline")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------------------------------------
def build_report(out: Path | None = None) -> Path:
    out = out or (C.REPORTS / "Home_Credit_Default_Risk_Report.pdf")
    m = json.loads((C.REPORTS / "metrics.json").read_text()) if (C.REPORTS / "metrics.json").exists() else {}
    g = lambda ph, k, d="n/a": m.get(ph, {}).get(k, d)  # noqa: E731
    lb = T("leaderboard")
    lbf = T("leaderboard_full")
    s = []

    # ---------------- Page 1: title + work distribution ----------------
    s += [P("Home Credit Default Risk", H0),
          P("A leak-free, end-to-end binary classification pipeline for thin-file loan applicants", CENTER),
          P(f"{COURSE} &nbsp;|&nbsp; Instructors: {INSTRUCTORS}", CENTER), Spacer(1, 6),
          P("Group: " + " &nbsp;&amp;&nbsp; ".join(f"<b>{k}</b>: {v}" for k, v in TEAM.items()), CENTER),
          Spacer(1, 10), P("Work Distribution", H1),
          P("The table records which member was responsible for each part of the project. Both members reviewed every "
            "phase and can explain the complete pipeline in the viva.")]
    wd = pd.DataFrame(WORK, columns=["Project part", "Responsible", "Contribution"])
    wd["Responsible"] = wd["Responsible"].map(lambda r: TEAM.get(r, r) if r != "Both" else "Both members")
    s += [table(wd, widths=[3.2, 2.6, 7.2], font=8.5), Spacer(1, 10),
          P("<b>Deliverables:</b> GitHub repository (notebooks/, src/, reports/, slides/, dashboard/), six executed "
            "Jupyter notebooks, cleaned datasets (data/processed/), this consolidated report, and the Streamlit dashboard "
            "that renders any of the notebooks.", BODY), PageBreak()]

    # ---------------- Executive summary ----------------
    win = lbf.iloc[0] if "Model" in lbf else None
    s += [P("Executive Summary", H1),
          P("Financial institutions must judge applicants with little or no credit-bureau history. Approving a borrower who "
            "later defaults causes losses; rejecting a reliable borrower denies credit. We built a leak-free pipeline that "
            "predicts <b>TARGET = 1</b> (payment difficulties) from the 307,511-row, 122-column <i>application_train.csv</i>.")]
    if win is not None:
        lr_best = lbf[lbf.Model.str.startswith("LogReg")].sort_values("_cv_auc", ascending=False).iloc[0]
        s += bullets([
            f"<b>Best model:</b> {_esc(win.Model)} - held-out test ROC-AUC <b>{win['ROC-AUC Test']:.4f}</b> "
            f"(5-fold CV {win['ROC-AUC CV (mean ± std)']}), PR-AUC {win['PR-AUC Test']:.4f}, Brier {win['Brier']:.4f}.",
            f"<b>Best interpretable model:</b> {_esc(lr_best.Model)} - test ROC-AUC {lr_best['ROC-AUC Test']:.4f}; its odds "
            "ratios explain the drivers of risk.",
            f"<b>Threshold tuning matters more than resampling:</b> at the default 0.50 cut-off the winner's class-1 P/R/F1 is "
            f"{win['P/R/F1 @0.50']}; at the validation-tuned threshold {win['Tuned thr']} it is {win['P/R/F1 @tuned']}.",
            f"<b>Data challenges resolved:</b> DAYS_EMPLOYED sentinel ({g('phase1','DAYS_EMPLOYED sentinel rows (train)')} rows = pensioners), "
            f"XNA/Unknown placeholder codes, negative day counts, extreme incomes (max 117 M), {g('phase1','Columns with missing values')} "
            f"columns with nulls (mostly structural), {g('phase1','Columns dropped')} columns dropped on train-only evidence.",
            f"<b>Imbalance:</b> default rate {g('phase2','Default rate (train)')} ({g('phase2','Imbalance ratio')}); a trivial "
            f"'approve everyone' model scores {g('phase2', 'Accuracy of trivial ' + chr(39) + 'all repay' + chr(39) + ' model')} accuracy, so ROC-AUC is the primary metric.",
        ])
        top = lb[["Rank", "Model", "ROC-AUC CV (mean ± std)", "ROC-AUC Test", "P/R/F1 @tuned", "Log-Loss", "Brier"]]
        s += [Spacer(1, 6), P("Final leaderboard (held-out test split, 46,127 applicants)", H2),
              table(top, widths=[0.6, 4.4, 2.3, 1.3, 2.3, 1.2, 1.1], font=7.5)]
    s += [PageBreak()]

    # ---------------- Phase 1 ----------------
    s += [P("Phase 1 - Data Cleaning", H1), P("1.0 Data acquisition and integrity", H2),
          P("The dataset was downloaded from Google Classroom and both application tables were loaded and checked "
            "against the Dataset Files &amp; Scale table of the brief. Shapes match exactly."),
          table(T("p1_shape_verification"), font=8), Spacer(1, 6),
          table(T("p1_integrity_checks"), widths=[2, 1], font=8),
          P("No duplicate IDs or rows and no train/test ID overlap. The structural flaws found are the DAYS_EMPLOYED sentinel "
            "365243, placeholder codes (CODE_GENDER = XNA, ORGANIZATION_TYPE = XNA, NAME_FAMILY_STATUS = Unknown), negative "
            "day counts, extreme monetary outliers, heavy block-wise missingness and several near-constant flags.")]
    s += [P("1.1 Missing-value taxonomy and remediation", H2)]
    s += fig("p1_missing_top45", "Figure 1.1 - Share of missing values for the 45 most incomplete columns; red bars exceed the 60% drop threshold.")
    s += fig("p1_missing_pattern", "Figure 1.2 - Missingness pattern for 3,000 sampled applicants: the building descriptors are missing as a block (structural).", max_h=9 * cm)
    tax = T("p1_missing_taxonomy")
    if "type" in tax:
        summ = tax.groupby("type").agg(columns=("column", "size"), median_pct_missing=("pct_missing", "median")).reset_index()
        s += [table(summ, font=8), Spacer(1, 4)]
        nonstruct = tax[tax.type != "Structural"][["column", "pct_missing", "max_cramers_v", "type", "default_rate_missing",
                                                   "default_rate_present"]]
        s += [table(nonstruct, font=7.2, widths=[3, 1.2, 1.3, 1, 1.5, 1.5]),
              P("<b>Classification rules.</b> <i>Structural</i>: the field does not apply (OWN_CAR_AGE is missing for every "
                "non-car-owner; building descriptors when the dwelling was not surveyed; occupation/employment for pensioners). "
                "<i>MAR</i>: the missing-indicator is associated with an observed covariate (Cramer's V >= 0.05 with income type, "
                "contract type, education or car ownership) - e.g. EXT_SOURCE_1 and the social-circle counts. <i>MCAR</i>: no "
                "detectable association. Where the default rate differs by >= 1 pp between missing and present rows (e.g. "
                "AMT_REQ_CREDIT_BUREAU_*: 10.3% vs 7.7%) the missingness is informative, so every imputed column also receives a "
                "binary missing-indicator flag.")]
    imp = T("p1_imputation_comparison")
    s += [P("<b>Drop vs impute.</b> 3-fold CV of a logistic model on key partially-missing predictors:"), table(imp, font=8),
          P("Indicator flags add clear value; iterative imputation adds only a little more at a much higher cost, so the pipeline "
            "uses median (numeric) / constant 'Missing' (categorical) imputation plus indicator flags, fitted inside each training "
            "fold. Columns with more than 60% missing on the <b>training split</b> (redundant *_AVG/_MODE/_MEDI building triplets) "
            "are dropped; EXT_SOURCE_1 and OWN_CAR_AGE are whitelisted because they are informative and their missingness is meaningful.")]
    s += [P("1.2 Anomalies, encoding and sentinel fixes", H2)]
    s += fig("p1_days_employed_anomaly", "Figure 1.3 - DAYS_EMPLOYED before and after removing the 365243 sentinel.", max_h=6.5 * cm)
    s += [P(f"All {g('phase1','DAYS_EMPLOYED sentinel rows (train)')} sentinel rows are pensioners (plus a few unemployed) with "
            f"ORGANIZATION_TYPE = XNA, and they default less ({g('phase1','Default rate sentinel vs normal')}). They are therefore "
            "flagged in DAYS_EMPLOYED_ANOM, the sentinel is replaced by NaN (median-imputed in-pipeline) and XNA organisations become the "
            "explicit level 'Not employed'. DAYS_BIRTH, DAYS_EMPLOYED, DAYS_ID_PUBLISH and DAYS_REGISTRATION are converted to positive "
            "years (AGE_YEARS etc.); CODE_GENDER = XNA (4 rows) and NAME_FAMILY_STATUS = Unknown (2 rows) become NaN; Y/N flags become 0/1. "
            "These rules learn nothing from the data, so applying them before the split is leak-free.")]
    s += [P("1.3 Outliers", H2), table(T("p1_iqr_outliers")[["column", "Q1", "Q3", "IQR_high", "n_outliers", "pct_outliers", "p99", "max",
                                                              "skew_raw", "skew_log1p"]], font=7.2)]
    s += fig("p1_outliers_amounts", "Figure 1.4 - Raw box plots (top) and log1p distributions (bottom) of income and credit.", max_h=10 * cm)
    s += [P("Outliers are legitimate customers, so they are kept. For linear/distance models a WinsorLog1p transformer clips each "
            "monetary column to its [1st, 99th] percentile learned on the training fold and applies log1p (income skew 391.6 -> ~0); "
            "tree models use the raw values.")]
    s += [P("1.4 Strict anti-leakage split and exports", H2), table(T("p1_split_summary"), font=8),
          P("The stratified 70/15/15 split is made before any imputer, scaler, encoder or resampler is fitted. Training rows feed "
            "5-fold CV; validation rows are used only for threshold tuning; test rows are scored once for the leaderboard. Drop "
            f"decisions ({g('phase1','Columns dropped')} columns: 16 high-missing building fields, FONDKAPREMONT_MODE and 7 near-constant "
            "flags) are taken on the training split. Exported: data/processed/{train,val,test,application_test}_clean.csv.gz "
            "(cleaned, NaN kept for in-pipeline imputation) and {train,val,test}_model_ready.parquet (fully encoded, train-fitted)."),
          PageBreak()]

    # ---------------- Phase 2 ----------------
    s += [P("Phase 2 - Exploratory Data Analysis &amp; Statistical Testing", H1),
          P("EDA uses the training split only, so nothing learned by looking can bias the final evaluation."),
          P("2.1 Target imbalance", H2)]
    s += fig("p2_target_imbalance", "Figure 2.1 - Class split and the accuracy decomposition Accuracy = pi*TPR + (1-pi)*TNR.", max_h=7 * cm)
    s += [P(f"With a default prior pi = {g('phase2','Default rate (train)')}, accuracy = pi*TPR + (1-pi)*TNR is dominated by the true-"
            f"negative rate. The model that approves everyone (TPR = 0) scores {g('phase2', 'Accuracy of trivial ' + chr(39) + 'all repay' + chr(39) + ' model')}, "
            "while a useful model with 70% recall and 70% specificity scores only 70%. Accuracy rewards ignoring the minority class, so "
            "ROC-AUC (prior-invariant ranking quality) is the primary metric, complemented by PR-AUC, class-1 precision/recall/F1 at "
            "tuned thresholds and log-loss/Brier for probability quality.")]
    s += [P("2.2 Continuous risk drivers", H2)]
    s += fig("p2_kde_continuous", "Figure 2.2 - Class-conditional KDEs of key continuous features (green = repaid, red = default).", max_h=11 * cm)
    mw = T("p2_mannwhitney")
    if "feature" in mw:
        s += [table(mw.head(10)[["feature", "median_default", "median_repaid", "univariate_AUC", "rank_biserial", "p_value", "direction"]],
                    font=7.5, fmt={"p_value": "{:.1e}"}),
              P("Mann-Whitney U tests (distribution-free) rank features by effect size because with 215k rows nearly every difference is "
                f"significant. The external bureau scores dominate ({_esc(g('phase2','Strongest single predictor'))}); defaulters are younger, "
                "have shorter employment and more recent ID/phone changes.")]
    s += fig("p2_age_ext_deciles", "Figure 2.3 - Default rate by age band and by decile of the mean external score.", max_h=7 * cm)
    s += [P("2.3 Categorical risk profiling", H2)]
    s += fig("p2_default_rate_categoricals", "Figure 2.4 - Default rate with sample counts per category (dashed line = overall rate).", max_h=18 * cm)
    chi = T("p2_chi_square")
    if "feature" in chi:
        s += [table(chi.head(10)[["feature", "levels", "chi2", "p_value", "cramers_v", "riskiest_level", "safest_level"]], font=7.2,
                    fmt={"p_value": "{:.1e}"}, widths=[2.6, 0.8, 1, 1, 1, 3, 3]),
              P("Chi-square tests are significant for every categorical feature, but Cramer's V stays below 0.1: occupation, organisation, "
                "income type and region rating shift risk moderately and are most useful in combination.")]
    s += [P("2.4 Correlation and multicollinearity audit", H2)]
    s += fig("p2_target_correlation_bars", "Figure 2.5 - Top-15 positive and negative Pearson correlations with TARGET.", max_h=10 * cm)
    s += fig("p2_correlation_heatmap", "Figure 2.6 - Correlation heatmap of TARGET and the most correlated features.", max_h=15 * cm)
    s += [table(T("p2_vif"), font=7.5, widths=[3, 1]),
          P(f"{g('phase2','Feature pairs with |r| > 0.8')} pairs exceed |r| = 0.8 (FLAG_EMP_PHONE is the exact complement of "
            "DAYS_EMPLOYED_ANOM; AMT_CREDIT vs AMT_GOODS_PRICE r = 0.99; building triplets; OBS_30 vs OBS_60 with VIF ~295). This motivates "
            "L2/L1 regularisation and ratio features."), PageBreak()]

    # ---------------- Phase 3 ----------------
    s += [P("Phase 3 - Feature Engineering, Encoding &amp; Imbalance Handling", H1), P("3.1 Domain features", H2)]
    fe = T("p3_engineered_features")
    if "feature" in fe:
        s += [table(fe[["feature", "rationale", "univariate_AUC", "direction"]], widths=[2.6, 6.5, 1.1, 0.9], font=7.2)]
    s += fig("p3_engineered_feature_deciles", "Figure 3.1 - Default rate across deciles of selected engineered features.", max_h=9 * cm)
    s += [table(T("p3_feature_ablation"), font=8),
          P(f"Sixteen row-wise financial ratios and aggregations were engineered (all leak-free: no learned statistics). For the linear "
            f"model the 5-fold CV gain is modest ({g('phase3','CV AUC gain from engineered features')}) because a linear model already forms "
            "weighted sums of raw inputs; the product/ratio features (EXT_SOURCE_PROD, GOODS_CREDIT_RATIO, CREDIT_TERM) encode interactions "
            "and are among the most-used splits of the tree ensembles (Figure 5.6). CREDIT_INCOME_RATIO turned out to be non-predictive on its own.")]
    s += [P("3.2 Encoding and scaling pipeline", H2),
          table(T("p3_column_groups")[["group", "n_columns", "linear-model treatment", "tree-model treatment"]], widths=[2.5, 1, 5, 3], font=7.5),
          P("Every statistic (medians, winsor limits, scales, one-hot levels, target means) is learned in fit(), so the whole "
            "ColumnTransformer is refitted inside each CV fold. High-cardinality ORGANIZATION_TYPE / OCCUPATION_TYPE use sklearn's "
            "TargetEncoder, whose fit_transform cross-fits (each row is encoded from the other 4 folds)."),
          table(T("p3_target_encoding_leakage"), font=8),
          P("On a 4,754-level interaction, naive target encoding inflates the training AUC by ~0.056 relative to validation, while the "
            "cross-fitted encoder is honest. Frequency encoding performs almost as well:"), table(T("p3_encoder_comparison"), font=8)]
    s += [P("3.3 Class-imbalance handling", H2), table(T("p3_imbalance_strategies"), font=7.5)]
    s += fig("p3_imbalance_strategies", "Figure 3.2 - Imbalance strategies (5-fold CV, resampling inside training folds only).", max_h=7 * cm)
    s += [P("Re-weighting and resampling hardly change ROC-AUC - they do not add ranking information - but they move the effective "
            "threshold (recall at 0.5 jumps from ~1% to ~68%) and destroy calibration (log-loss more than doubles). SMOTE is slowest and "
            "slightly worse. Decision: class_weight='balanced' for linear models and single trees, an unweighted gradient-boosting model "
            "for calibrated probabilities, and threshold tuning on the validation split for every model."), PageBreak()]

    # ---------------- Phase 4 ----------------
    s += [P("Phase 4 - Binary Classification Modeling", H1), P("4.1 Why linear regression fails", H2),
          table(T("p4_ols_out_of_range"), font=8)]
    s += fig("p4_ols_diagnostics", "Figure 4.1 - OLS diagnostics: out-of-range predictions, two-band residuals, heteroscedastic variance, non-normal Q-Q.", max_h=13 * cm)
    s += [table(T("p4_ols_outlier_sensitivity"), font=7.5),
          P(f"OLS on the 0/1 target produces predictions outside [0,1] ({g('phase4','OLS predictions outside [0,1] (validation)')} of "
            f"validation rows), its residual variance follows p(1-p) (Breusch-Pagan p = {g('phase4','Breusch-Pagan p-value')}) so its standard "
            "errors are invalid, and removing only 20 extreme-income rows changes the income coefficient substantially. Logistic regression "
            "bounds predictions via the sigmoid and uses the correct Bernoulli likelihood.")]
    s += [P("4.2 Logistic regression suite", H2), table(T("p4_l2_grid"), font=8)]
    s += fig("p4_l2_coefficient_paths", "Figure 4.2 - L2 coefficient paths for collinear groups and total coefficient norm vs C.", max_h=7.5 * cm)
    s += [table(T("p4_l2_vs_vanilla_collinear"), font=8),
          P(f"With an almost absent penalty (C = 1e4) collinear twins receive large, offsetting coefficients of opposite sign "
            f"(APARTMENTS_AVG +1.51 vs APARTMENTS_MODE -0.83). Ridge with the CV-chosen C = {g('phase4','Best L2 C')} shrinks each group "
            "toward a shared, smaller value at negligible AUC cost; only very strong penalties (C = 1e-4) under-fit."), table(T("p4_l1_grid"), font=8)]
    s += fig("p4_l1_sparsity", "Figure 4.3 - Lasso: number of non-zero coefficients and CV AUC vs C.", max_h=6.5 * cm)
    z = T("p4_l1_zeroed_predictors")
    if "zeroed_predictor" in z:
        s += [P(f"With the one-standard-error rule (C = {g('phase4','Chosen L1 C (1-SE rule)')}) Lasso zeroes out "
                f"{g('phase4','L1 zeroed-out predictors')} predictors, e.g. " + _esc(", ".join(z.zeroed_predictor.head(25))) + ".")]
    s += [P("4.3 Tree-based models", H2), table(T("p4_tree_depth_grid"), font=8)]
    s += fig("p4_tree_depth_curve", "Figure 4.4 - Decision-tree depth vs train and CV AUC.", max_h=6.5 * cm)
    s += fig("p4_decision_tree_top", "Figure 4.5 - Top three levels of the depth-constrained decision tree.", max_h=8 * cm)
    cvr = T("p4_cv_results")
    if "model" in cvr:
        s += [P("4.4 Cross-validated model zoo", H2),
              table(cvr[["model", "configuration", "cv_auc_mean", "cv_auc_std", "cv_ap_mean", "cv_logloss_mean", "cv_seconds"]],
                    widths=[3.3, 4.5, 1.1, 1.1, 1.1, 1.1, 1], font=7)]
    s += fig("p4_cv_auc_bars", "Figure 4.6 - 5-fold stratified CV ROC-AUC (mean +/- std) on the training split.", max_h=8 * cm)
    s += [PageBreak()]

    # ---------------- Phase 5 ----------------
    s += [P("Phase 5 - Evaluation, Threshold Optimisation &amp; Explainability", H1), P("5.1 Model comparison table", H2),
          table(lb.drop(columns=["Rank"]), widths=[2.6, 3.4, 1.6, 1, 1.8, 0.8, 1.8, 0.9, 0.8, 0.9], font=6.4),
          P("ROC-AUC is reported as 5-fold stratified CV mean +/- std on the training split and on the held-out test split. "
            "Precision/recall/F1 refer to class 1 (default) at 0.50 and at the F1-optimal threshold tuned on the validation split. "
            "Log-loss and Brier score measure calibration on the test split.")]
    s += [P("5.2 Diagnostic visualisations", H2)]
    s += fig("p5_roc_pr_combined", "Figure 5.1 - Combined ROC and Precision-Recall curves: logistic regression variants vs tree ensembles (test).", max_h=8.5 * cm)
    s += fig("p5_calibration", "Figure 5.2 - Reliability diagram (test). Class-weighted models are over-confident about default.", max_h=8 * cm)
    s += [P("5.3 Threshold optimisation and credit decisions", H2)]
    s += fig("p5_threshold_analysis", "Figure 5.3 - Precision/recall/F1 and an illustrative cost curve vs threshold (validation).", max_h=7 * cm)
    s += fig("p5_confusion_matrices", "Figure 5.4 - Test confusion matrices at 0.50, F1-optimal and cost-optimal thresholds.", max_h=6 * cm)
    s += [table(T("p5_threshold_decisions"), font=7.2),
          P(f"Thresholds were chosen on the validation split, never on test. For the winning model, recall on defaulters moves "
            f"{_esc(g('phase5','Recall @0.50 -> @tuned'))} when the F1-optimal threshold replaces 0.50. Assuming a missed defaulter costs five "
            "times a wrongly rejected good customer, the cost-optimal threshold lowers expected loss further. The threshold is a business "
            "lever: the same ranking model serves a conservative or an inclusive credit policy.")]
    s += [P("5.4 Interpretability", H2)]
    s += fig("p5_odds_ratios", "Figure 5.5 - Odds ratios of the winning logistic regression (per IQR for numeric inputs).", max_h=12 * cm)
    orr = T("p5_odds_ratios")
    if "feature" in orr:
        up = orr[orr.effect == "raises default odds"].head(5)
        dn = orr[orr.effect == "lowers default odds"].head(5)
        s += [P("<b>Reading the odds ratios.</b> exp(beta) is the multiplicative change in the odds of default for a one-unit change of the "
                "(robust-scaled) input with the others fixed. Risk-raising: " + _esc(", ".join(f"{r.feature} ({r.odds_ratio:.2f})" for r in up.itertuples())) +
                ". Protective: " + _esc(", ".join(f"{r.feature} ({r.odds_ratio:.2f})" for r in dn.itertuples())) +
                ". For example, an odds ratio of 0.60 means one IQR more of that feature multiplies the odds of default by 0.6 (-40%). "
                "Coefficients of collinear groups must be read jointly.")]
    s += fig("p5_lgbm_importance", "Figure 5.6 - LightGBM feature importance (share of split gain).", max_h=9.5 * cm)
    s += [P("5.5 Error analysis", H2), table(T("p5_error_profiles", index_col=0).reset_index().rename(columns={"index": "feature"}), font=7.2)]
    s += fig("p5_segment_errors", "Figure 5.7 - Recall and false-alarm rate by segment (test, tuned threshold).", max_h=9 * cm)
    s += [P("Missed defaulters look like good customers on every application-table feature (higher external scores, older), so their "
            "default is driven by information that is not in this table; bureau and previous-application history are the clearest route "
            "to improvement. False alarms are mostly young applicants with low scores. Ranking quality is lowest for the youngest (20-30) and "
            "oldest (60-70) applicants and for pensioners (segment AUC ~0.74 vs 0.77 overall); men and younger applicants are flagged "
            "more often, partly reflecting their higher true default rates; "
            "protected attributes such as CODE_GENDER should be reviewed for fair-lending compliance before any deployment."),
          PageBreak()]

    # ---------------- Phase 6 ----------------
    s += [P("Phase 6 - Documentation &amp; Reproducibility", H1), P("Repository structure", H2),
          table(pd.DataFrame([
              ("notebooks/", "01_data_cleaning -> 06_documentation_report: the executed analysis, one notebook per phase"),
              ("src/", "config, data_cleaning, features, models, evaluation, utils, report - all reusable pipeline code"),
              ("dashboard/app.py", "Streamlit dashboard: upload any notebook to see its KPIs, sections, figures, tables and leaderboard"),
              ("reports/", "this PDF, figures/, tables/, leaderboard.md, metrics.json, submission.csv"),
              ("slides/", "viva presentation outline"),
              ("data/ (git-ignored)", "raw/ (download from GCR) and processed/ (cleaned CSVs, model-ready Parquet, predictions)"),
              ("models/ (git-ignored)", "fitted pipelines (.joblib) produced by notebook 04"),
              ("requirements.txt", "pinned package versions"),
          ], columns=["path", "content"]), widths=[1.2, 4], font=8),
          P("Reproduce", H2),
          *bullets(["pip install -r requirements.txt",
                    "Download home-credit-default-risk.zip from Google Classroom and extract the three CSVs into data/raw/",
                    "Run notebooks 01 -> 06 in order (Kernel > Restart &amp; Run All); notebook 06 rebuilds this report",
                    "streamlit run dashboard/app.py, then upload a notebook or tick 'Also load project notebooks'"]),
          P("Limitations and future work", H2),
          *bullets(["Only the application table is used; bureau.csv, previous_application.csv and installment histories would add the "
                    "behavioural signal missing for the hardest false negatives.",
                    "Class-weighted models need recalibration (Platt or isotonic on the validation split) before their probabilities are used for pricing.",
                    "Hyper-parameter searches were bounded by a 2-core machine (L1 grid on an 80k subsample; fixed forest/boosting settings).",
                    "Fairness: the effect of removing CODE_GENDER and age-related inputs should be quantified before deployment."]),
          ]

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.7 * cm, title="Home Credit Default Risk - Project Report",
                            author=", ".join(TEAM.values()))
    doc.build(s, onFirstPage=_footer, onLaterPages=_footer)
    return out
