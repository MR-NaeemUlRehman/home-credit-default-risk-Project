"""Phase 4 - model zoo. Every model is an end-to-end pipeline:
DomainFeatures -> ColumnTransformer (fit in-fold) -> [resampler, train folds only] -> estimator.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import DomainFeatures, add_domain_features, build_preprocessor

RS = C.RANDOM_STATE


def make_pipeline(estimator, X_sample: pd.DataFrame, family: str = "linear", sampler=None,
                  high_card: str = "target", scaler: str = "robust", memory=None) -> ImbPipeline:
    X_feat = add_domain_features(X_sample.head(2000))
    steps = [("features", DomainFeatures()),
             ("preprocess", build_preprocessor(X_feat, family=family, high_card=high_card, scaler=scaler))]
    if sampler is not None:
        steps.append(("resample", sampler))
    steps.append(("model", estimator))
    return ImbPipeline(steps, memory=memory)


def logreg(C_=1.0, l1=False, balanced=True, max_iter=300):
    """Logistic regression (sklearn >= 1.8 API: C=np.inf means no penalty, l1_ratio=1 means L1).

    newton-cholesky is exact second-order and very fast when n_samples >> n_features (215k x ~220);
    liblinear is used for the L1 path because it supports sparse (zeroed) solutions.
    """
    cw = "balanced" if balanced else None
    if l1:
        return LogisticRegression(C=C_, l1_ratio=1.0, solver="liblinear", tol=1e-3, max_iter=max_iter,
                                  class_weight=cw, random_state=RS)
    return LogisticRegression(C=C_, solver="newton-cholesky", max_iter=max_iter, class_weight=cw)


def model_zoo(X_sample: pd.DataFrame, best_C_l2: float = 0.1, best_C_l1: float = 0.05,
              tree_depth: int = 7, memory=None) -> dict:
    """name -> (pipeline, short configuration string for the leaderboard).

    `memory` (a joblib.Memory) lets all models of the same family share the fitted preprocessing of each CV fold.
    """
    mp = functools.partial(make_pipeline, memory=memory)
    Z = {}
    Z["LogReg - vanilla MLE (no penalty, no weighting)"] = (
        mp(logreg(np.inf, balanced=False), X_sample),
        "C=inf (unpenalised MLE), class_weight=None, threshold 0.5 / tuned")
    Z["LogReg - vanilla MLE + class_weight=balanced"] = (
        mp(logreg(np.inf, balanced=True), X_sample),
        "C=inf, class_weight=balanced (cost-sensitive)")
    Z["LogReg - L2 + SMOTE"] = (
        mp(logreg(1.0, balanced=False), X_sample, sampler=SMOTE(random_state=RS, k_neighbors=5)),
        "C=1, SMOTE on training folds only")
    Z["LogReg - L2 + RandomUnderSampler"] = (
        mp(logreg(1.0, balanced=False), X_sample, sampler=RandomUnderSampler(random_state=RS)),
        "C=1, 1:1 random undersampling on training folds only")
    Z["LogReg - L2 (Ridge), tuned C"] = (
        mp(logreg(best_C_l2, balanced=True), X_sample),
        f"l1_ratio=0, C={best_C_l2:g} (grid-searched), class_weight=balanced")
    Z["LogReg - L1 (Lasso), tuned C"] = (
        mp(logreg(best_C_l1, l1=True, balanced=True), X_sample),
        f"l1_ratio=1 (liblinear), C={best_C_l1:g} (grid-searched), class_weight=balanced")
    Z["Decision Tree (depth-constrained)"] = (
        mp(DecisionTreeClassifier(max_depth=tree_depth, min_samples_leaf=200,
                                             class_weight="balanced", random_state=RS), X_sample, family="tree"),
        f"max_depth={tree_depth}, min_samples_leaf=200, class_weight=balanced")
    Z["Random Forest (bagging)"] = (
        mp(RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=50,
                                             max_features="sqrt", max_samples=0.5,
                                             class_weight="balanced_subsample", n_jobs=-1, random_state=RS),
                      X_sample, family="tree"),
        "200 trees, max_depth=16, min_samples_leaf=50, max_samples=0.5, balanced_subsample")
    Z["LightGBM (gradient boosting)"] = (
        mp(LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                                     n_jobs=-1, random_state=RS, verbose=-1), X_sample, family="tree"),
        "700 trees, lr=0.03, 31 leaves, row/col subsampling, no reweighting (threshold tuned)")
    return Z


class OLSProbabilityClassifier(ClassifierMixin, BaseEstimator):
    """Ordinary Least Squares on the 0/1 target, exposed with a classifier API.

    predict_proba returns the raw OLS prediction clipped to [0, 1] (so log-loss is defined);
    `raw_predict` returns the unclipped linear output used in the Phase-4 diagnostic.
    """

    def fit(self, X, y):
        self.lr_ = LinearRegression().fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def raw_predict(self, X):
        return self.lr_.predict(X)

    def predict_proba(self, X):
        p = np.clip(self.lr_.predict(X), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
