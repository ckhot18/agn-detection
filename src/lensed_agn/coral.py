"""Correlation Alignment (CORAL) for unsupervised feature-level domain adaptation.

Implements Sun et al. (2016) CORAL:
    X_source_aligned = (X_source - mu_source) @ C_source^{-1/2} @ C_target^{1/2} + mu_target
where C_source and C_target are regularized covariance matrices estimated
strictly from source training features and unlabeled target training features.
"""

from __future__ import annotations

import numpy as np


def _matrix_power_sym(mat: np.ndarray, power: float, eps: float = 1e-8) -> np.ndarray:
    """Compute symmetric matrix power via eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, eps)
    return (eigvecs * (eigvals ** power)) @ eigvecs.T


class CoralAligner:
    """Unsupervised Correlation Alignment (CORAL) transformer."""

    def __init__(self, reg: float = 1e-3) -> None:
        """Initialize CORAL with covariance regularization strength.

        Args:
            reg: Diagonal regularization added to covariance matrices (reg * I).
        """
        self.reg = float(reg)
        self.mu_source_: np.ndarray | None = None
        self.mu_target_: np.ndarray | None = None
        self.transform_matrix_: np.ndarray | None = None

    def fit(self, X_source: np.ndarray, X_target_unlabeled: np.ndarray) -> "CoralAligner":
        """Fit whitening and re-coloring transform from source train to unlabeled target train.

        Args:
            X_source: Source training features of shape (n_s, d).
            X_target_unlabeled: Unlabeled target training features of shape (n_t, d).

        Returns:
            Fitted CoralAligner instance.
        """
        Xs = np.asarray(X_source, dtype=np.float64)
        Xt = np.asarray(X_target_unlabeled, dtype=np.float64)
        if Xs.ndim != 2 or Xt.ndim != 2 or Xs.shape[1] != Xt.shape[1]:
            raise ValueError("Source and target must be 2D arrays with equal feature counts")

        d = Xs.shape[1]
        self.mu_source_ = Xs.mean(axis=0)
        self.mu_target_ = Xt.mean(axis=0)

        cs = np.cov(Xs, rowvar=False, ddof=1) + self.reg * np.eye(d)
        ct = np.cov(Xt, rowvar=False, ddof=1) + self.reg * np.eye(d)

        cs_inv_sqrt = _matrix_power_sym(cs, -0.5)
        ct_sqrt = _matrix_power_sym(ct, 0.5)
        self.transform_matrix_ = cs_inv_sqrt @ ct_sqrt
        return self

    def transform(self, X_source: np.ndarray) -> np.ndarray:
        """Align source features into the target feature space."""
        if self.mu_source_ is None or self.mu_target_ is None or self.transform_matrix_ is None:
            raise RuntimeError("CoralAligner must be fitted before calling transform")
        Xs = np.asarray(X_source, dtype=np.float64)
        return (Xs - self.mu_source_) @ self.transform_matrix_ + self.mu_target_
