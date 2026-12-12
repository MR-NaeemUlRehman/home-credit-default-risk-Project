"""Phase 3 - domain feature engineering and the leak-free preprocessing ColumnTransformer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)

from . import config as C
from .data_cleaning import WinsorLog1p

# Each engineered feature with its credit-risk rationale (used in notebook + report)
FEATURE_RATIONALE = {
    "CREDIT_INCOME_RATIO": "Loan size relative to income (leverage); higher = harder to repay.",
    "ANNUITY_INCOME_RATIO": "Debt-service-to-income: share of yearly income consumed by the instalment.",
    "CREDIT_TERM": "Annuity / credit = repayment speed; its inverse approximates the number of monthly instalments.",
    "GOODS_CREDIT_RATIO": "Goods price / credit (loan-to-value proxy); <1 means fees/insurance were financed.",
    "EMPLOYED_TO_AGE_RATIO": "Share of adult life in current job - employment stability.",
    "INCOME_PER_PERSON": "Household income divided by family size - real disposable capacity.",
    "EXT_SOURCE_MEAN": "Average of the three external bureau scores (strongest raw signals).",
    "EXT_SOURCE_MIN": "Worst external score - a single bad bureau view is a red flag.",
    "EXT_SOURCE_STD": "Disagreement between bureaus - uncertainty about the applicant.",
    "EXT_SOURCE_PROD": "Product of the scores - sharply penalises any low score.",
    "EXT_SOURCE_N_MISSING": "How many bureau scores are absent (thin credit file).",
    "AGE_AT_LOAN_END": "Applicant age when the loan would be fully repaid.",
    "DOCUMENT_COUNT": "Number of documents supplied (FLAG_DOCUMENT_* sum).",
    "BUREAU_ENQUIRIES_TOTAL": "Total credit-bureau enquiries in the last year (credit hunger).",
    "SOCIAL_CIRCLE_DEFAULT_RATE": "Share of social-circle contacts that defaulted (30 DPD).",
    "REGION_MISMATCH_COUNT": "How many home/work/registration region mismatches exist.",
}


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return r.replace([np.inf, -np.inf], np.nan)


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise (stateless) financial ratios & aggregations - safe before or after the split."""
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = _safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = _safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TERM"] = _safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    df["GOODS_CREDIT_RATIO"] = _safe_div(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
    df["EMPLOYED_TO_AGE_RATIO"] = _safe_div(df["YEARS_EMPLOYED"], df["AGE_YEARS"])
    df["INCOME_PER_PERSON"] = _safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_PROD"] = ext.prod(axis=1, min_count=3)
    df["EXT_SOURCE_N_MISSING"] = ext.isna().sum(axis=1).astype("int8")
    # credit / annuity ~ number of monthly instalments -> /12 gives years to full repayment
    df["AGE_AT_LOAN_END"] = df["AGE_YEARS"] + _safe_div(df["AMT_CREDIT"], df["AMT_ANNUITY"]) / 12.0
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1).astype("int16")
    enq_cols = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    df["BUREAU_ENQUIRIES_TOTAL"] = df[enq_cols].sum(axis=1, min_count=1)
    df["SOCIAL_CIRCLE_DEFAULT_RATE"] = _safe_div(df["DEF_30_CNT_SOCIAL_CIRCLE"], df["OBS_30_CNT_SOCIAL_CIRCLE"] + 1)
    reg_cols = ["REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
                "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"]
    df["REGION_MISMATCH_COUNT"] = df[reg_cols].sum(axis=1).astype("int8")
    return df


class DomainFeatures(BaseEstimator, TransformerMixin):
    """sklearn wrapper so feature engineering can live inside a Pipeline."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_domain_features(X)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by its relative frequency in the fit data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        self.cols_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols_)
        return np.column_stack([X[c].map(m).fillna(0.0).astype(float).values
                                for c, m in zip(self.cols_, self.maps_)])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_freq" for c in self.cols_], dtype=object)


def split_columns(X: pd.DataFrame):
    """Return (skewed numeric, other numeric, low-card categorical, high-card categorical)."""
    cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) in ("string", "str", "category")]
    num = [c for c in X.columns if c not in cat and c != C.ID_COL]
    high = [c for c in cat if c in C.HIGH_CARDINALITY or X[c].nunique() > C.HIGH_CARD_THRESHOLD]
    low = [c for c in cat if c not in high]
    skewed = [c for c in C.SKEWED_AMOUNTS + ["INCOME_PER_PERSON"] if c in num]
    other = [c for c in num if c not in skewed]
    return skewed, other, low, high


def build_preprocessor(X: pd.DataFrame, family: str = "linear", high_card: str = "target",
                       scaler: str = "robust") -> ColumnTransformer:
    """Leak-free ColumnTransformer. Every statistic is learned in `fit` (inside the CV fold).

    family='linear' : winsorize+log1p heavy-tailed amounts, median-impute + missing flags, scale.
    family='tree'   : median-impute + missing flags only (trees are scale/monotone invariant).
    high_card       : 'target' (in-fold cross-fitted TargetEncoder) or 'frequency'.
    """
    skewed, other, low, high = split_columns(X)
    Scaler = RobustScaler if scaler == "robust" else StandardScaler
    if family == "linear":
        skew_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("winsor_log", WinsorLog1p()), ("scale", Scaler())])
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                             ("scale", Scaler())])
    else:
        skew_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])
    low_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                         ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.001,
                                               sparse_output=False))])
    if high_card == "target":
        enc = TargetEncoder(target_type="binary", cv=5)
    else:
        enc = FrequencyEncoder()
    high_steps = [("impute", SimpleImputer(strategy="constant", fill_value="Missing")), ("enc", enc)]
    if family == "linear":
        high_steps.append(("scale", StandardScaler()))
    high_pipe = Pipeline(high_steps)
    return ColumnTransformer([
        ("skewed", skew_pipe, skewed),
        ("num", num_pipe, other),
        ("ohe", low_pipe, low),
        ("high_card", high_pipe, high),
    ], remainder="drop", verbose_feature_names_out=True)
