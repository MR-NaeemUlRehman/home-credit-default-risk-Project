"""Phase 1 - data acquisition, auditing and leak-free cleaning utilities.

Design rule: everything in `clean_stateless` is a row-wise rule that learns nothing
from the data (no means, medians, quantiles), so it is safe to apply before the split.
Anything that *learns* (drop thresholds, imputers, winsor limits, encoders, scalers,
resamplers) is fitted on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

from . import config as C

# --------------------------------------------------------------------------------------
# Acquisition
# --------------------------------------------------------------------------------------

def load_raw(name: str = "application_train.csv") -> pd.DataFrame:
    return pd.read_csv(C.DATA_RAW / name)


def verify_shapes() -> pd.DataFrame:
    """Load both application tables and compare with the brief's Dataset Files & Scale table."""
    rows = []
    for fname, (er, ec) in C.EXPECTED_SHAPES.items():
        path = C.DATA_RAW / fname
        df = pd.read_csv(path)
        rows.append({
            "file": fname, "expected_rows": er, "received_rows": df.shape[0],
            "expected_cols": ec, "received_cols": df.shape[1],
            "size_MB": round(path.stat().st_size / 1e6, 1),
            "match": df.shape == (er, ec),
        })
    return pd.DataFrame(rows)


def integrity_checks(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    checks = {
        "duplicate SK_ID_CURR (train)": int(train[C.ID_COL].duplicated().sum()),
        "fully duplicated rows (train)": int(train.duplicated().sum()),
        "SK_ID_CURR overlap train/test": len(set(train[C.ID_COL]) & set(test[C.ID_COL])),
        "TARGET missing": int(train[C.TARGET].isna().sum()),
        "TARGET values outside {0,1}": int((~train[C.TARGET].isin([0, 1])).sum()),
        "columns in train not in test": str(sorted(set(train.columns) - set(test.columns))),
        "DAYS_EMPLOYED == 365243 (train)": int((train["DAYS_EMPLOYED"] == C.DAYS_EMPLOYED_SENTINEL).sum()),
        "DAYS_EMPLOYED == 365243 (test)": int((test["DAYS_EMPLOYED"] == C.DAYS_EMPLOYED_SENTINEL).sum()),
        "CODE_GENDER == 'XNA' (train)": int((train["CODE_GENDER"] == "XNA").sum()),
        "ORGANIZATION_TYPE == 'XNA' (train)": int((train["ORGANIZATION_TYPE"] == "XNA").sum()),
        "NAME_FAMILY_STATUS == 'Unknown' (train)": int((train["NAME_FAMILY_STATUS"] == "Unknown").sum()),
        "max AMT_INCOME_TOTAL (train)": float(train["AMT_INCOME_TOTAL"].max()),
    }
    return pd.DataFrame({"check": list(checks), "value": [str(v) for v in checks.values()]})


# --------------------------------------------------------------------------------------
# Missing-value taxonomy
# --------------------------------------------------------------------------------------

HOUSING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")
HOUSING_CATS = ["FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE",
                "EMERGENCYSTATE_MODE", "TOTALAREA_MODE"]


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a, b)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def missing_taxonomy(df: pd.DataFrame, mar_threshold: float = 0.05) -> pd.DataFrame:
    """Quantify and classify missingness for every column that has any.

    * Structural  - missing *by design* (the field does not apply): OWN_CAR_AGE for
      non-car-owners, building descriptors (*_AVG/_MODE/_MEDI) for applicants whose
      dwelling was not surveyed, OCCUPATION_TYPE / DAYS_EMPLOYED for pensioners.
    * MAR         - missingness indicator is associated with *observed* covariates
      (Cramer's V with income type / contract type / education above `mar_threshold`).
    * MCAR        - no detectable association with observed covariates.
    The default-rate gap between missing and present rows is reported as an MNAR hint.
    """
    probes = ["NAME_INCOME_TYPE", "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE", "FLAG_OWN_CAR"]
    out = []
    n = len(df)
    for col in df.columns:
        miss = df[col].isna()
        k = int(miss.sum())
        if k == 0 or col == C.TARGET:
            continue
        v = max(_cramers_v(miss, df[p].fillna("NA")) for p in probes if p in df and p != col)
        if col == "OWN_CAR_AGE":
            kind, why = "Structural", "Only car owners have a car age (missing <=> FLAG_OWN_CAR = 'N')"
        elif col.endswith(HOUSING_SUFFIXES) or col in HOUSING_CATS:
            kind, why = "Structural", "Building/apartment block not surveyed for this applicant (block-wise co-missing)"
        elif col in ("OCCUPATION_TYPE", "DAYS_EMPLOYED", "YEARS_EMPLOYED"):
            kind, why = "Structural", "Pensioners / unemployed have no occupation or employment length"
        elif v >= mar_threshold:
            kind, why = "MAR", f"Missingness depends on observed covariates (max Cramer's V = {v:.2f})"
        else:
            kind, why = "MCAR", f"No association with observed covariates (max Cramer's V = {v:.2f})"
        row = {"column": col, "n_missing": k, "pct_missing": round(100 * k / n, 2),
               "dtype": str(df[col].dtype), "max_cramers_v": round(v, 3), "type": kind, "evidence": why}
        if C.TARGET in df:
            row["default_rate_missing"] = round(df.loc[miss, C.TARGET].mean(), 4)
            row["default_rate_present"] = round(df.loc[~miss, C.TARGET].mean(), 4)
            gap = row["default_rate_missing"] - row["default_rate_present"]
            row["missing_is_predictive"] = bool(abs(gap) >= 0.01 and k >= 100)  # >= 1 pp gap -> keep a flag
        out.append(row)
    return pd.DataFrame(out).sort_values("pct_missing", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Stateless (row-wise) cleaning - safe before the split
# --------------------------------------------------------------------------------------

DAY_COLS_TO_YEARS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
}


def clean_stateless(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1. DAYS_EMPLOYED sentinel 365243 (~1000 years) -> flag + NaN
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == C.DAYS_EMPLOYED_SENTINEL).astype("int8")
    df.loc[df["DAYS_EMPLOYED"] == C.DAYS_EMPLOYED_SENTINEL, "DAYS_EMPLOYED"] = np.nan

    # 2. Negative day counts (relative to application date) -> positive year scales
    for src, dst in DAY_COLS_TO_YEARS.items():
        df[dst] = (-df[src] / 365.25).round(4) + 0.0  # +0.0 removes -0.0
    df["DAYS_LAST_PHONE_CHANGE"] = -df["DAYS_LAST_PHONE_CHANGE"] + 0.0  # positive days
    df = df.drop(columns=list(DAY_COLS_TO_YEARS))

    # 3. Rare / placeholder categorical codes
    df.loc[df["CODE_GENDER"] == "XNA", "CODE_GENDER"] = np.nan          # 4 rows -> imputed (mode) in pipeline
    df.loc[df["NAME_FAMILY_STATUS"] == "Unknown", "NAME_FAMILY_STATUS"] = np.nan
    # ORGANIZATION_TYPE 'XNA' is exactly the pensioner/unemployed group -> meaningful level
    df.loc[df["ORGANIZATION_TYPE"] == "XNA", "ORGANIZATION_TYPE"] = "Not employed"

    # 4. Binary Y/N strings -> 0/1 integers
    for col in ("FLAG_OWN_CAR", "FLAG_OWN_REALTY"):
        df[col] = (df[col] == "Y").astype("int8")

    # 5. Tidy category strings (strip whitespace, unify separators)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("object").where(df[col].isna(), df[col].astype(str).str.strip())
    return df


# --------------------------------------------------------------------------------------
# Split + learned cleaning decisions (fit on train only)
# --------------------------------------------------------------------------------------

def stratified_split(df: pd.DataFrame, seed: int = C.RANDOM_STATE):
    """70/15/15 stratified train/validation/test split, done before ANY fitted transform."""
    train_val, test = train_test_split(df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=seed)
    rel_val = C.VAL_SIZE / (1 - C.TEST_SIZE)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val[C.TARGET], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def columns_to_drop(train: pd.DataFrame, threshold: float = C.DROP_MISSING_THRESHOLD,
                    keep: list[str] | None = None, nzv_share: float = 0.9995) -> pd.DataFrame:
    """Decide drops from the TRAIN split only: extreme missingness and near-zero variance."""
    keep = set(keep or C.KEEP_DESPITE_MISSING)
    rows = []
    for col in train.columns:
        if col in (C.TARGET, C.ID_COL) or col in keep:
            continue
        pm = train[col].isna().mean()
        top = train[col].value_counts(normalize=True, dropna=False).iloc[0]
        if pm > threshold:
            rows.append({"column": col, "reason": f"missing {pm:.1%} > {threshold:.0%}", "pct_missing": round(100 * pm, 2)})
        elif top >= nzv_share:
            rows.append({"column": col, "reason": f"near-zero variance (top value {top:.3%})", "pct_missing": round(100 * pm, 2)})
    return pd.DataFrame(rows)


def iqr_outlier_report(df: pd.DataFrame, cols, k: float = 1.5) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        rows.append({"column": c, "Q1": q1, "Q3": q3, "IQR_low": lo, "IQR_high": hi,
                     "n_outliers": int(((s < lo) | (s > hi)).sum()),
                     "pct_outliers": round(100 * ((s < lo) | (s > hi)).mean(), 2),
                     "p1": s.quantile(0.01), "p99": s.quantile(0.99), "max": s.max(),
                     "skew_raw": round(s.skew(), 2), "skew_log1p": round(np.log1p(s.clip(lower=0)).skew(), 2)})
    return pd.DataFrame(rows)


class WinsorLog1p(BaseEstimator, TransformerMixin):
    """Clip each column to [q_low, q_high] quantiles learned on the fit data, then log1p.

    Used only in the linear / distance-model preprocessing branch for heavy-tailed
    monetary columns. Quantiles are learned inside each CV fold => no leakage.
    """

    def __init__(self, q_low: float = 0.01, q_high: float = 0.99, log: bool = True):
        self.q_low, self.q_high, self.log = q_low, q_high, log

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q_low, axis=0)
        self.hi_ = np.nanquantile(X, self.q_high, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
        return np.log1p(np.clip(X, 0, None)) if self.log else X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)
