"""
baseline_regularization.py
==========================

Baseline covariance regularization methods used as comparison points for the
AD-cyclic estimator. This module is intentionally separate from ad_wiener.py
so that readers who want to compare AD-cyclic against an alternative
regularizer (other than the diagonal loading shipped here) can drop in their
own implementation by following the function signatures below.

Currently provided:
  - diagonal_loaded_covariance(X, lam): sample covariance plus lam * I.
  - optimal_diagonal_loading_lambda(R_signal, sigma_n2, M): the lam value
    that minimizes Frobenius distance from the population covariance under
    the canonical signal-plus-white-noise model used in Fig. 2.

Adding a new regularizer:
  Implement a function with signature
      regularizer(X, **kwargs) -> Rhat   (M x M, positive definite)
  where X is M-by-L (M dimension, L snapshots). Then call it from
  make_data.py just like diagonal_loaded_covariance is called.

License: MIT (see ../LICENSE). Patent notice: see ../PATENTS.md.
"""

import warnings

import numpy as np


def diagonal_loaded_covariance(X, lam, dtype=None):
    """
    Sample covariance plus lam * I. The standard regularization technique
    used to ensure positive-definiteness when the sample size L is smaller
    than the dimension M; canonical reference is Carlson 1988.

    Parameters
    ----------
    X : (M, L) ndarray
        Snapshot matrix; columns are independent observations.
    lam : float
        Diagonal-loading parameter; must be non-negative. A small positive
        value ensures invertibility; larger values trade variance reduction
        for bias toward the identity. Typical practice chooses
        lam = c * trace(R_hat) / M for some c in [0, 1].
    dtype : numpy dtype, optional
        Floating-point precision (np.float64 or np.longdouble). Defaults to
        the dtype of X.

    Returns
    -------
    R : (M, M) ndarray, positive definite

    Raises
    ------
    ValueError if lam < 0 or X has fewer than 1 snapshot.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (M by L); got shape {X.shape}")
    M, L = X.shape
    if M < 1 or L < 1:
        raise ValueError(f"X must have at least 1 row and 1 column; got {X.shape}")
    if lam < 0:
        raise ValueError(f"diagonal-loading lam must be non-negative; got {lam}")
    if lam == 0 and L < M:
        warnings.warn(
            f"diagonal_loaded_covariance: lam=0 and L={L} < M={M}; "
            "result will be rank-deficient and Wiener filter solve may fail",
            stacklevel=2,
        )

    if dtype is None:
        dtype = X.dtype
    Xc = X.astype(dtype, copy=False)
    R = (Xc @ Xc.conj().T) / L
    return R + lam * np.eye(M, dtype=dtype)


def optimal_diagonal_loading_lambda(R_signal, sigma_n2, M):
    """
    Oracle diagonal-loading parameter:
        lam* = (trace(R_signal) + sigma_n2 * M) / M^2.

    This is the value that, if known a priori, makes the diagonal-loaded
    sample covariance match the average eigenvalue of the observed
    covariance R_signal + sigma_n2 * I. Used in Fig. 2 as the benchmark.

    Parameters
    ----------
    R_signal : (M, M) ndarray
        True signal covariance.
    sigma_n2 : float
        White-noise variance.
    M : int
        Dimension.

    Returns
    -------
    lam : float, non-negative

    Raises
    ------
    ValueError on shape mismatch or negative noise variance.
    """
    if R_signal.shape != (M, M):
        raise ValueError(
            f"R_signal shape {R_signal.shape} does not match M={M}")
    if sigma_n2 < 0:
        raise ValueError(f"sigma_n2 must be non-negative; got {sigma_n2}")
    return (np.trace(R_signal).real + sigma_n2 * M) / (M ** 2)
