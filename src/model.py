"""Model: logistic regression shrunk toward the causal 60-day UP-rate baseline."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class BaselineBlend(BaseEstimator, ClassifierMixin):
    """p = w * p_logreg + (1 - w) * clip(up60, 0.05, 0.95).

    up60 (a feature) is exactly the instructor baseline once 60 labels are visible, so w=0 reproduces
    the baseline and w>0 adds the learned signal only as far as walk-forward CV supports it.
    """

    def __init__(self, C=0.01, w=1.0):
        self.C = C
        self.w = w

    def fit(self, X, y):
        self.lr_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000)).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        base = np.clip(X["up60"].to_numpy(dtype=float), 0.05, 0.95)
        p = self.w * self.lr_.predict_proba(X)[:, 1] + (1 - self.w) * base
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
