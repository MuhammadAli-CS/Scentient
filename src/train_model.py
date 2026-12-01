"""Multi-label odor model: Mordred descriptors -> probability of each of 138 odor descriptors.

The model is a blend of one-vs-rest logistic regression and a small neural
network (scikit-learn MLP). Both are a few MB, so the trained model can live
in the repository. A random forest scored about the same but was ~1 GB.
"""
import json
import logging
import os
from datetime import datetime, timezone

import joblib
import numpy as np
from scipy.special import expit
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from paths import IMPORTANCE_CSV, METRICS_JSON, MODEL_PKL

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

LR_C = 0.05
MLP_HIDDEN = (256,)
MLP_ALPHA = 1.0
MLP_SEEDS = (0, 1)


class OdorModel:
    """Preprocessing plus the blended classifiers, pickled as one object."""

    def __init__(self, labels):
        self.labels = list(labels)

    # -- preprocessing -------------------------------------------------
    def _prep_fit(self, X):
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.loc[:, X.notna().any()]
        X = X.fillna(0)
        X = X.loc[:, X.nunique() > 1]
        self.columns = X.columns.tolist()
        self.lo, self.hi = X.quantile(0.001), X.quantile(0.999)   # tame extreme descriptor values
        X = X.clip(self.lo, self.hi, axis=1)
        self.scaler = StandardScaler().fit(X)
        return self.scaler.transform(X)

    def transform(self, X):
        """Align to the training columns, zero non-finite values, clip, and standardize.

        Done in NumPy: the pandas version (label-aligned clip over ~1,400 columns) cost
        ~230 ms per molecule and dominated prediction latency. Same arithmetic, same result.
        """
        arr = X.reindex(columns=self.columns).to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        if getattr(self, "_bounds", None) is None:
            lo = self.lo.reindex(self.columns).to_numpy(dtype=np.float64)
            hi = self.hi.reindex(self.columns).to_numpy(dtype=np.float64)
            self._bounds = (np.where(np.isnan(lo), -np.inf, lo), np.where(np.isnan(hi), np.inf, hi))
        arr = np.clip(arr, *self._bounds)
        return (arr - self.scaler.mean_) / self.scaler.scale_

    # -- fitting / prediction -------------------------------------------
    def fit(self, X, Y):
        Z = self._prep_fit(X)
        self.lr = OneVsRestClassifier(LogisticRegression(C=LR_C, max_iter=500), n_jobs=-1).fit(Z, Y)
        self.mlps = [MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, alpha=MLP_ALPHA, early_stopping=True,
                                   max_iter=300, random_state=s).fit(Z, Y) for s in MLP_SEEDS]
        for m in self.mlps:  # halve the file size; float32 is plenty for inference
            m.coefs_ = [c.astype(np.float32) for c in m.coefs_]
            m.intercepts_ = [c.astype(np.float32) for c in m.intercepts_]
        return self

    def _lr_proba(self, Z):
        """One-vs-rest logistic regression as one matrix product.

        Same arithmetic as `self.lr.predict_proba` (expit of each binary model's decision
        function), without a Python loop over 138 estimators. The stacked weights are built
        on first use, so models pickled before this method existed work unchanged.
        """
        if getattr(self, "_lr_stack", None) is None:
            W = np.vstack([est.coef_.ravel() for est in self.lr.estimators_])
            b = np.array([est.intercept_[0] for est in self.lr.estimators_])
            self._lr_stack = (W, b)
        W, b = self._lr_stack
        return expit(Z @ W.T + b)

    def predict_proba(self, X):
        Z = self.transform(X)
        p_lr = self._lr_proba(Z)
        p_mlp = np.mean([m.predict_proba(Z.astype(np.float32)) for m in self.mlps], axis=0)
        return 0.5 * p_lr + 0.5 * p_mlp

    def descriptor_importance(self):
        """Mean absolute logistic-regression weight per (standardized) descriptor, across all labels."""
        coefs = np.vstack([est.coef_.ravel() for est in self.lr.estimators_])
        return pd.Series(np.abs(coefs).mean(axis=0), index=self.columns).sort_values(ascending=False)


def macro_auc(Y, P):
    cols = [j for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
    return float(np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in cols])), {
        j: float(roc_auc_score(Y[:, j], P[:, j])) for j in cols}


def top_k_hit_rate(Y, P, k=3):
    """Share of molecules where at least one of the k highest-scored descriptors is a true label."""
    top = np.argsort(-P, axis=1)[:, :k]
    return float(np.mean([Y[i, top[i]].any() for i in range(len(Y))]))


def train_model(X, Y, labels, folds=5, model_path=MODEL_PKL, metrics_path=METRICS_JSON,
                importance_csv=IMPORTANCE_CSV, progress=None):
    """Cross-validate, then fit on everything and save the model, metrics and importances."""
    X = X.reset_index(drop=True)
    P = np.zeros(Y.shape, dtype=float)
    for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=42).split(X)):
        if progress:
            progress(f"Cross-validation fold {f + 1} of {folds}")
        P[te] = OdorModel(labels).fit(X.iloc[tr], Y[tr]).predict_proba(X.iloc[te])
    auc, per_label = macro_auc(Y, P)
    # Baseline: always predict the most common descriptors, in order of frequency.
    prevalence = Y.mean(axis=0)
    baseline = np.tile(prevalence, (len(Y), 1))
    logging.info(f"{folds}-fold macro ROC AUC {auc:.3f}, top-3 hit rate {top_k_hit_rate(Y, P):.3f}")

    if progress:
        progress("Fitting the final model on all molecules")
    model = OdorModel(labels).fit(X, Y)
    model.prevalence = dict(zip(labels, prevalence.round(4).tolist()))
    joblib.dump(model, model_path, compress=3)
    model.descriptor_importance().head(50).rename_axis("feature").reset_index(name="weight").to_csv(importance_csv, index=False)

    metrics = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "model": f"Logistic regression + {len(MLP_SEEDS)} neural networks, averaged",
        "n_molecules": int(len(X)),
        "n_features": int(len(model.columns)),
        "n_labels": int(len(labels)),
        "cv_folds": folds,
        "macro_auc": round(auc, 4),
        "top3_hit_rate": round(top_k_hit_rate(Y, P), 4),
        "top3_hit_rate_baseline": round(top_k_hit_rate(Y, baseline), 4),
        "per_label": {labels[j]: {"auc": round(a, 3), "molecules": int(Y[:, j].sum())} for j, a in per_label.items()},
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logging.info(f"Saved model to {model_path} ({os.path.getsize(model_path) / 1e6:.1f} MB)")
    return metrics
