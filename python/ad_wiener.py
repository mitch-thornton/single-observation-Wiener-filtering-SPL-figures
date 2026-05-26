"""
ad_wiener.py
============

Reference Python implementation of the Algebraic-Diversity (AD) cyclic
group-averaged covariance estimator and the Wiener filter constructed from
it.

This module is the companion to:

    M. A. Thornton, "Single-Observation Wiener Filtering via Group-Averaged
    Covariance Estimation," IEEE Signal Processing Letters, 2026.

The module provides:
  - Signal covariance generators: circulant_ar1, circulant_pink,
    mixed_ar1_tone
  - Sample generators: sample_signal, sample_white
  - The AD-cyclic estimator: cyclic_group_averaged_covariance
  - The conventional sample covariance: sample_covariance
  - Closed-form Wiener MSE and oracle Wiener MSE (no Monte Carlo)

Baseline regularization methods (diagonal loading) live in the separate
module baseline_regularization, and are re-exported below for backward
compatibility.

Precision: all functions accept an optional dtype argument. Pass
np.longdouble for extended precision (80-bit on Linux x86_64; falls back
to float64 on platforms that do not provide longer-than-double floats).
The Cholesky and FFT operations may downcast to float64 internally on
some platforms; the higher precision still helps the accumulator-heavy
matrix products and trace computations in the Wiener-MSE closed form.

License: MIT (see ../LICENSE).
Patent notice: see ../PATENTS.md.
"""

import warnings

import numpy as np
from scipy.linalg import circulant, solve

# Re-export baseline regularization for callers that imported from here in v1.
from baseline_regularization import (  # noqa: F401
    diagonal_loaded_covariance,
    optimal_diagonal_loading_lambda,
)

# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------

def _validate_M(M):
    if not isinstance(M, (int, np.integer)) or M < 1:
        raise ValueError(f"M must be a positive integer; got {M!r}")
    if M > 16384:
        warnings.warn(
            f"M={M} is unusually large for this reference implementation; "
            "the AD-cyclic estimator scales as O(M log M) but the Wiener-MSE "
            "matrix products are O(M^3)",
            stacklevel=3,
        )


def _validate_rho(rho, name="rho"):
    if not np.isfinite(rho):
        raise ValueError(f"{name} must be finite; got {rho!r}")
    if abs(rho) >= 1.0:
        raise ValueError(
            f"{name} must satisfy |{name}| < 1 for a valid AR(1) covariance; "
            f"got {rho}")
    if abs(rho) > 0.999:
        warnings.warn(
            f"{name}={rho:.4f} is very close to unity; the AR(1) covariance "
            "is poorly conditioned",
            stacklevel=3,
        )


def _validate_sigma2(sigma_n2, name="sigma_n2"):
    if sigma_n2 < 0:
        raise ValueError(f"{name} must be non-negative; got {sigma_n2}")
    if sigma_n2 == 0:
        warnings.warn(
            f"{name}=0 makes the noise covariance singular; "
            "the Wiener filter degenerates to the identity",
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# Signal covariance generators
# ---------------------------------------------------------------------------

def circulant_ar1(M, rho, dtype=np.float64):
    """
    M x M circulant covariance for a circular AR(1) process with parameter
    rho. Diagonal is 1.0; matched to the cyclic group Z_M.
    """
    _validate_M(M)
    _validate_rho(rho)
    k = np.arange(M)
    d = np.minimum(k, M - k)
    first_row = (rho ** d).astype(dtype)
    return circulant(first_row).astype(dtype, copy=False)


def circulant_pink(M, alpha=1.0, eps=1e-3, dtype=np.float64):
    """
    M x M circulant covariance for a circular pink (1/f^alpha) process on
    the cyclic frequency grid f_k = k/M with the spectrum folded to
    [0, 1/2]. Normalized so R[0, 0] = 1.
    """
    _validate_M(M)
    if not np.isfinite(alpha):
        raise ValueError(f"alpha must be finite; got {alpha!r}")
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative; got {alpha}")
    if alpha > 4.0:
        warnings.warn(
            f"alpha={alpha} is unusually large; the implied PSD is very "
            "steep and the resulting covariance may be ill-conditioned",
            stacklevel=2,
        )
    if eps <= 0:
        raise ValueError(f"eps must be strictly positive; got {eps}")
    k = np.arange(M)
    f = np.minimum(k, M - k) / M
    psd = 1.0 / (f ** alpha + eps)
    psd[0] = psd[1]
    r = np.fft.ifft(psd).real
    R = circulant(r)
    diag0 = R[0, 0]
    if diag0 <= 0:
        raise ValueError(
            "circulant_pink produced a non-positive diagonal; "
            "check alpha and eps")
    return (R / diag0).astype(dtype, copy=False)


def mixed_ar1_tone(M, rho, freq_bin, weight_tone=0.3, dtype=np.float64):
    """
    Sum of an AR(1) circulant and a circulant tone at the given DFT bin.
    Both components are circulant; sum is circulant.
    """
    _validate_M(M)
    _validate_rho(rho)
    if not isinstance(freq_bin, (int, np.integer)):
        raise ValueError(f"freq_bin must be an integer; got {freq_bin!r}")
    if freq_bin < 0 or freq_bin >= M:
        raise ValueError(
            f"freq_bin must be in [0, M-1]; got {freq_bin} for M={M}")
    if not 0.0 <= weight_tone <= 1.0:
        raise ValueError(
            f"weight_tone must be in [0, 1]; got {weight_tone}")

    R_ar = circulant_ar1(M, rho, dtype=dtype)
    S_tone = np.zeros(M)
    S_tone[freq_bin] = M / 2
    S_tone[(M - freq_bin) % M] = M / 2
    r_tone = np.fft.ifft(S_tone).real
    R_tone = circulant(r_tone)
    tr = np.trace(R_tone)
    if tr <= 0:
        raise ValueError("mixed_ar1_tone produced a non-positive tone trace")
    R_tone = (R_tone / tr * M).astype(dtype, copy=False)
    return ((1.0 - weight_tone) * R_ar
            + weight_tone * R_tone).astype(dtype, copy=False)


def circulant_narrowband_interferer(M, freq_bin=2, frac_interferer=0.7,
                                     dtype=np.float64):
    """
    Circulant noise covariance dominated by a narrowband interferer at the
    given DFT bin, plus a white-noise floor for invertibility. The
    interferer covariance is a rank-2 circulant tone matrix; the white
    component ensures positive-definiteness. Diagonal normalized to 1.0.
    """
    _validate_M(M)
    if not (1 <= freq_bin < M // 2):
        raise ValueError(
            f"freq_bin must be in [1, M/2-1] for non-degenerate tones; "
            f"got {freq_bin} for M={M}")
    if not (0.0 < frac_interferer < 1.0):
        raise ValueError(
            f"frac_interferer must be in (0, 1); got {frac_interferer}")
    S_tone = np.zeros(M)
    S_tone[freq_bin] = M / 2
    S_tone[(M - freq_bin) % M] = M / 2
    r_tone = np.fft.ifft(S_tone).real
    R_tone = circulant(r_tone)
    tr = np.trace(R_tone)
    if tr <= 0:
        raise ValueError(
            "circulant_narrowband_interferer produced non-positive trace")
    R_tone = R_tone / tr * M
    R = frac_interferer * R_tone + (1.0 - frac_interferer) * np.eye(M)
    return (R / R[0, 0]).astype(dtype, copy=False)


def sample_heavy_tailed_iid(noise_power, M, n_trials, rng,
                              p_burst=0.05, ratio_burst=25.0,
                              dtype=np.float64):
    """
    Draw n_trials snapshots of dimension M with i.i.d. heavy-tailed
    components. Each entry is drawn independently from a Tukey-style
    contaminated normal mixture: with probability (1 - p_burst) from
    N(0, v1), with probability p_burst from N(0, ratio_burst * v1), with
    v1 chosen so the per-element variance equals noise_power.

    Returns (M, n_trials) array. Effective covariance is noise_power * I,
    identical in covariance to a white-noise model, but the heavier tails
    increase the variance of the AD-cyclic estimator and so increase the
    average data-driven Wiener MSE relative to the Gaussian case.
    """
    _validate_M(M)
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1; got {n_trials}")
    if not (0.0 <= p_burst <= 1.0):
        raise ValueError(f"p_burst must be in [0, 1]; got {p_burst}")
    if ratio_burst < 1.0:
        raise ValueError(f"ratio_burst must be >= 1; got {ratio_burst}")
    if noise_power < 0:
        raise ValueError(f"noise_power must be non-negative; got {noise_power}")
    v1 = noise_power / ((1.0 - p_burst) + p_burst * ratio_burst)
    v2 = ratio_burst * v1
    is_burst = rng.random((M, n_trials)) < p_burst
    z = rng.standard_normal((M, n_trials))
    return (z * np.sqrt(np.where(is_burst, v2, v1))).astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# Sample generation
# ---------------------------------------------------------------------------

def sample_signal(R, n_trials, rng, dtype=None):
    """
    Draw n_trials independent zero-mean Gaussian vectors with covariance R.
    Returns (M, n_trials) array.

    For longdouble dtype, the Cholesky factorization itself is performed at
    float64 (numpy.linalg.cholesky does not support extended precision), but
    the subsequent matrix product L @ Z is done at the requested dtype, which
    still yields the precision benefit on the accumulator-heavy step.
    """
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"R must be square; got shape {R.shape}")
    M = R.shape[0]
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1; got {n_trials}")
    if dtype is None:
        dtype = R.dtype

    Rd = R.astype(dtype, copy=False) + (1e-12 * np.eye(M, dtype=dtype))
    # numpy.linalg.cholesky requires float32 or float64; cast for the factor
    # and recast back. The matrix product L @ Z preserves the requested dtype.
    try:
        L_f64 = np.linalg.cholesky(Rd.astype(np.float64, copy=False))
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "sample_signal: Cholesky failed; R may not be positive definite"
        ) from exc
    L = L_f64.astype(dtype, copy=False)

    Z = rng.standard_normal((M, n_trials)).astype(dtype, copy=False)
    return L @ Z


def sample_white(M, n_trials, rng, dtype=np.float64):
    """n_trials standard-normal vectors of dimension M."""
    _validate_M(M)
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1; got {n_trials}")
    return rng.standard_normal((M, n_trials)).astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------------

def sample_covariance(X):
    """(1/L) sum_l x_l x_l^H from X of shape (M, L)."""
    if X.ndim != 2:
        raise ValueError(f"X must be 2D; got shape {X.shape}")
    _, L = X.shape
    if L < 1:
        raise ValueError(f"X must have at least 1 column; got shape {X.shape}")
    return (X @ X.conj().T) / L


def cyclic_group_averaged_covariance(X):
    """
    Cyclic group-averaged covariance estimator (the AD-cyclic estimator).
    For each snapshot x_l, the average over all M cyclic shifts of
    x_l x_l^H is a circulant matrix whose first row is the cyclic
    autocorrelation of x_l divided by M:

        F_G(x_l)[i, j] = (1 / M) * sum_k x_l[(i+k) mod M] x_l[(j+k) mod M]^*.

    Computed via FFT in O(M log M) per snapshot. Averaged over L snapshots.
    Returns the full-rank M x M circulant estimate.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D; got shape {X.shape}")
    M, L = X.shape
    if M < 1 or L < 1:
        raise ValueError(
            f"X must have at least 1 row and 1 column; got {X.shape}")

    is_real = np.isrealobj(X) or np.allclose(X.imag, 0)
    R_hat = np.zeros((M, M), dtype=complex)
    for l in range(L):
        x = X[:, l]
        Xf = np.fft.fft(x)
        r = np.fft.ifft(np.abs(Xf) ** 2) / M
        R_hat += circulant(r)
    R_hat /= L
    if is_real:
        R_hat = R_hat.real
    return R_hat


# ---------------------------------------------------------------------------
# Closed-form Wiener MSE
# ---------------------------------------------------------------------------

def wiener_filter_mse(R_signal, sigma_n2, R_hat, M, R_noise=None):
    """
    Closed-form Wiener-filter MSE evaluated against R_signal and noise
    covariance R_noise. R_noise = sigma_n2 * I if not provided.

    The filter uses R_hat in the numerator and a white-noise denominator
    sigma_n2_assumed * I, where sigma_n2_assumed = trace(R_noise) / M.

    Per-element MSE = (1/M) trace((W - I) R_signal (W - I)^T
                                + W R_noise W^T).
    """
    _validate_M(M)
    if R_signal.shape != (M, M):
        raise ValueError(
            f"R_signal shape {R_signal.shape} does not match M={M}")
    if R_hat.shape != (M, M):
        raise ValueError(
            f"R_hat shape {R_hat.shape} does not match M={M}")
    if R_noise is None:
        _validate_sigma2(sigma_n2)
        R_noise = sigma_n2 * np.eye(M, dtype=R_signal.dtype)
    else:
        if R_noise.shape != (M, M):
            raise ValueError(
                f"R_noise shape {R_noise.shape} does not match M={M}")

    sigma_n2_assumed = np.trace(R_noise).real / M
    if sigma_n2_assumed <= 0:
        warnings.warn(
            "wiener_filter_mse: noise covariance has non-positive trace; "
            "the Wiener filter degenerates",
            stacklevel=2,
        )
        sigma_n2_assumed = max(sigma_n2_assumed, np.finfo(float).tiny)

    R_obs_hat = R_hat + sigma_n2_assumed * np.eye(M, dtype=R_signal.dtype)
    try:
        W = solve(R_obs_hat, R_hat, assume_a="pos").T
    except np.linalg.LinAlgError:
        warnings.warn(
            "wiener_filter_mse: positive-definite solve failed; "
            "falling back to pseudo-inverse",
            stacklevel=2,
        )
        W = np.linalg.pinv(R_obs_hat) @ R_hat
    WI = W - np.eye(M, dtype=R_signal.dtype)
    term1 = WI @ R_signal @ WI.conj().T
    term2 = W @ R_noise @ W.conj().T
    return np.real(np.trace(term1 + term2)) / M


def oracle_wiener_mse(R_signal, sigma_n2, M, R_noise=None):
    """
    Oracle Wiener MSE with full knowledge of R_signal and R_noise.
    W* = R_signal (R_signal + R_noise)^{-1};
    MSE = (1/M) trace((I - W*) R_signal).
    """
    _validate_M(M)
    if R_signal.shape != (M, M):
        raise ValueError(
            f"R_signal shape {R_signal.shape} does not match M={M}")
    if R_noise is None:
        _validate_sigma2(sigma_n2)
        R_noise = sigma_n2 * np.eye(M, dtype=R_signal.dtype)
    R_obs = R_signal + R_noise
    W = solve(R_obs, R_signal, assume_a="pos").T
    return np.real(np.trace((np.eye(M, dtype=R_signal.dtype) - W)
                            @ R_signal)) / M
