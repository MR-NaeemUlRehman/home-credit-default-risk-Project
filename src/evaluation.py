"""Phase 5 - evaluation, threshold optimisation and plotting helpers."""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate

from . import config as C

SCORING = {"roc_auc": "roc_auc", "neg_log_loss": "neg_log_loss",
           "neg_brier": "neg_brier_score", "avg_precision": "average_precision"}


def cv_evaluate(pipe, X, y, n_splits: int = 5, n_jobs: int = 1) -> dict:
    """5-fold stratified CV on the TRAIN split. Preprocessing/resampling are re-fitted per fold."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=C.RANDOM_STATE)
    t0 = time.time()
    r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs, error_score="raise")
    return {"cv_auc_mean": r["test_roc_auc"].mean(), "cv_auc_std": r["test_roc_auc"].std(),
            "cv_logloss_mean": -r["test_neg_log_loss"].mean(), "cv_brier_mean": -r["test_neg_brier"].mean(),
            "cv_ap_mean": r["test_avg_precision"].mean(), "cv_fold_aucs": r["test_roc_auc"].round(4).tolist(),
            "cv_seconds": round(time.time() - t0, 1)}


def tune_threshold(y_true, proba, metric: str = "f1") -> float:
    """Pick the probability cut-off maximising F1 on the VALIDATION split (never on test)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


def class1_metrics(y_true, proba, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    return {"precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0)}


def full_report(name, config, cv, y_val, p_val, y_test, p_test) -> dict:
    thr = tune_threshold(y_val, p_val)
    p_clip = np.clip(p_test, 1e-7, 1 - 1e-7)
    d05, dt = class1_metrics(y_test, p_test, 0.5), class1_metrics(y_test, p_test, thr)
    return {
        "Model": name, "Configuration": config,
        "ROC-AUC CV (mean ± std)": f"{cv['cv_auc_mean']:.4f} ± {cv['cv_auc_std']:.4f}",
        "ROC-AUC Test": round(roc_auc_score(y_test, p_test), 4),
        "P/R/F1 @0.50": f"{d05['precision']:.3f} / {d05['recall']:.3f} / {d05['f1']:.3f}",
        "Tuned thr": round(thr, 3),
        "P/R/F1 @tuned": f"{dt['precision']:.3f} / {dt['recall']:.3f} / {dt['f1']:.3f}",
        "Log-Loss": round(log_loss(y_test, p_clip), 4),
        "Brier": round(brier_score_loss(y_test, p_test), 4),
        "PR-AUC Test": round(average_precision_score(y_test, p_test), 4),
        # numeric copies for sorting / plotting
        "_cv_auc": cv["cv_auc_mean"], "_cv_std": cv["cv_auc_std"], "_f1_tuned": dt["f1"],
        "_f1_05": d05["f1"], "_recall_tuned": dt["recall"], "_precision_tuned": dt["precision"],
    }


def plot_roc_pr(curves: dict, y_true, title_suffix: str = "(held-out test set)", path=None):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    base = y_true.mean()
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax[0].plot(fpr, tpr, lw=1.6, label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_true, p)
        ax[1].plot(rc, pr, lw=1.6, label=f"{name} (AP={average_precision_score(y_true, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="Random (AUC=0.5)")
    ax[1].axhline(base, color="k", ls="--", lw=0.8, label=f"No-skill (AP={base:.3f})")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=f"ROC curves {title_suffix}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall curves {title_suffix}")
    for a in ax:
        a.legend(fontsize=7.5, loc="best"); a.grid(alpha=0.3)
    fig.tight_layout()
    if path: fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_calibration(curves: dict, y_true, path=None):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, p in curves.items():
        frac, mean = calibration_curve(y_true, p, n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=3, lw=1.3, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfectly calibrated")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed default rate", title="Reliability diagram (test)")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3); fig.tight_layout()
    if path: fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_confusion(y_true, proba, thr, title, ax):
    cm = confusion_matrix(y_true, (proba >= thr).astype(int))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}\n({v / cm.sum():.1%})", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=9)
    ax.set_xticks([0, 1], ["Pred: repay", "Pred: default"]); ax.set_yticks([0, 1], ["True: repay", "True: default"])
    ax.set_title(title, fontsize=10)
    return cm
