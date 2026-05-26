#!/usr/bin/env python3
"""
test_corner_cases.py
====================

Exercises corner cases of the Python reference implementation:

  - Smallest meaningful M (M=2, M=4)
  - Large M (M=128) — sanity check on FFT scaling
  - Boundary parameters: rho=0 (white signal), rho close to 1
  - SNR extremes: very low (-30 dB) and very high (60 dB)
  - L=1 (single snapshot, the canonical case)
  - L > M (well-conditioned sample covariance regime)
  - Pink noise alpha=0 (degenerate, falls back to flat) and alpha=2 (Brownian)
  - Mixed signal with weight_tone=0 (pure AR) and weight_tone=1 (pure tone)
  - freq_bin at the boundaries (0 and M-1)
  - Invalid inputs (rho=1, M=0, lambda<0) raise the right exceptions
  - Singular noise covariance (sigma_n2=0) emits a warning, does not crash

This is a smoke test, not an exhaustive correctness proof. It catches
regressions and obvious numerical pathologies.
"""

import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ad_wiener as ad
import baseline_regularization as baseline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class Counter:
    def __init__(self):
        self.passed = 0
        self.failed = 0
    def ok(self, name):
        self.passed += 1
        print(f"  PASS  {name}")
    def fail(self, name, msg):
        self.failed += 1
        print(f"  FAIL  {name}: {msg}")


def expect_no_exception(c, name, fn):
    try:
        fn()
        c.ok(name)
    except Exception as e:
        c.fail(name, f"raised {type(e).__name__}: {e}")


def expect_exception(c, name, fn, exc_type=ValueError):
    try:
        fn()
        c.fail(name, "no exception was raised")
    except exc_type:
        c.ok(name)
    except Exception as e:
        c.fail(name, f"raised {type(e).__name__} instead of {exc_type.__name__}")


def expect_warning(c, name, fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            fn()
        except Exception as e:
            c.fail(name, f"raised {type(e).__name__}: {e}")
            return
        if any(issubclass(item.category, Warning) for item in w):
            c.ok(name)
        else:
            c.fail(name, "expected a warning, got none")


def expect_finite(c, name, value):
    if np.isfinite(value):
        c.ok(name)
    else:
        c.fail(name, f"value is non-finite: {value}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def main():
    c = Counter()
    rng = np.random.default_rng(31)

    # Generators with valid inputs
    expect_no_exception(c, "circulant_ar1 M=2 rho=0.5",
                        lambda: ad.circulant_ar1(2, 0.5))
    expect_no_exception(c, "circulant_ar1 M=4 rho=0",
                        lambda: ad.circulant_ar1(4, 0.0))
    expect_no_exception(c, "circulant_ar1 M=128 rho=0.7",
                        lambda: ad.circulant_ar1(128, 0.7))
    expect_no_exception(c, "circulant_ar1 M=16 rho=-0.5",
                        lambda: ad.circulant_ar1(16, -0.5))

    expect_no_exception(c, "circulant_pink M=16 alpha=1",
                        lambda: ad.circulant_pink(16, alpha=1.0))
    expect_no_exception(c, "circulant_pink M=16 alpha=0",
                        lambda: ad.circulant_pink(16, alpha=0.0))
    expect_no_exception(c, "circulant_pink M=16 alpha=2",
                        lambda: ad.circulant_pink(16, alpha=2.0))

    expect_no_exception(c, "mixed_ar1_tone weight_tone=0",
                        lambda: ad.mixed_ar1_tone(16, 0.7, 3, 0.0))
    expect_no_exception(c, "mixed_ar1_tone weight_tone=1",
                        lambda: ad.mixed_ar1_tone(16, 0.7, 3, 1.0))
    expect_no_exception(c, "mixed_ar1_tone freq_bin=0",
                        lambda: ad.mixed_ar1_tone(16, 0.7, 0, 0.3))
    expect_no_exception(c, "mixed_ar1_tone freq_bin=M-1",
                        lambda: ad.mixed_ar1_tone(16, 0.7, 15, 0.3))

    # Invalid inputs raise ValueError
    expect_exception(c, "circulant_ar1 rho=1 raises",
                     lambda: ad.circulant_ar1(16, 1.0))
    expect_exception(c, "circulant_ar1 rho=-1 raises",
                     lambda: ad.circulant_ar1(16, -1.0))
    expect_exception(c, "circulant_ar1 rho=NaN raises",
                     lambda: ad.circulant_ar1(16, float("nan")))
    expect_exception(c, "circulant_ar1 M=0 raises",
                     lambda: ad.circulant_ar1(0, 0.5))
    expect_exception(c, "circulant_ar1 M=-1 raises",
                     lambda: ad.circulant_ar1(-1, 0.5))

    expect_exception(c, "circulant_pink alpha=-1 raises",
                     lambda: ad.circulant_pink(16, alpha=-1.0))
    expect_exception(c, "circulant_pink eps=0 raises",
                     lambda: ad.circulant_pink(16, eps=0.0))
    expect_exception(c, "circulant_pink eps=-1 raises",
                     lambda: ad.circulant_pink(16, eps=-1.0))

    expect_exception(c, "mixed_ar1_tone freq_bin=-1 raises",
                     lambda: ad.mixed_ar1_tone(16, 0.7, -1, 0.3))
    expect_exception(c, "mixed_ar1_tone freq_bin=M raises",
                     lambda: ad.mixed_ar1_tone(16, 0.7, 16, 0.3))
    expect_exception(c, "mixed_ar1_tone weight_tone=1.5 raises",
                     lambda: ad.mixed_ar1_tone(16, 0.7, 3, 1.5))
    expect_exception(c, "mixed_ar1_tone weight_tone=-0.1 raises",
                     lambda: ad.mixed_ar1_tone(16, 0.7, 3, -0.1))

    expect_exception(c, "diagonal_loaded lambda<0 raises",
                     lambda: baseline.diagonal_loaded_covariance(
                         np.zeros((4, 1)), -1.0))
    expect_exception(c, "optimal_diagonal sigma_n2<0 raises",
                     lambda: baseline.optimal_diagonal_loading_lambda(
                         np.eye(4), -1.0, 4))

    # Warnings on extreme but legal inputs
    expect_warning(c, "circulant_ar1 rho=0.9999 warns",
                   lambda: ad.circulant_ar1(16, 0.9999))
    expect_warning(c, "circulant_pink alpha=5 warns",
                   lambda: ad.circulant_pink(16, alpha=5.0))
    expect_warning(c, "diagonal_loaded lambda=0 with L<M warns",
                   lambda: baseline.diagonal_loaded_covariance(
                       np.zeros((16, 1)), 0.0))

    # Wiener MSE with valid inputs
    M = 16
    R = ad.circulant_ar1(M, 0.9)
    sigma_n2 = 0.1
    X = ad.sample_signal(R, 1, rng)
    R_ad = ad.cyclic_group_averaged_covariance(X)
    expect_finite(c, "wiener_filter_mse on standard input",
                  ad.wiener_filter_mse(R, sigma_n2, R_ad, M))
    expect_finite(c, "oracle_wiener_mse on standard input",
                  ad.oracle_wiener_mse(R, sigma_n2, M))

    # Wiener MSE at extreme SNRs
    expect_finite(c, "wiener_filter_mse at SNR=-30dB",
                  ad.wiener_filter_mse(R, 1000.0, R_ad, M))
    expect_finite(c, "wiener_filter_mse at SNR=60dB",
                  ad.wiener_filter_mse(R, 1e-6, R_ad, M))
    expect_finite(c, "oracle_wiener_mse at SNR=60dB",
                  ad.oracle_wiener_mse(R, 1e-6, M))

    # Wiener MSE at L=1 single snapshot, the canonical case
    R_sample_L1 = ad.sample_covariance(X)   # rank-1, deliberately so
    expect_finite(c, "wiener_filter_mse on rank-1 R_hat",
                  ad.wiener_filter_mse(R, sigma_n2, R_sample_L1, M))

    # Wiener MSE at L >> M
    X_many = ad.sample_signal(R, 256, rng)
    R_sample_full = ad.sample_covariance(X_many)
    expect_finite(c, "wiener_filter_mse on full-rank sample cov",
                  ad.wiener_filter_mse(R, sigma_n2, R_sample_full, M))

    # White signal (rho=0): AD-cyclic should still work
    R_white_signal = ad.circulant_ar1(M, 0.0)
    Xw = ad.sample_signal(R_white_signal, 1, rng)
    R_ad_w = ad.cyclic_group_averaged_covariance(Xw)
    expect_finite(c, "wiener_filter_mse on white signal",
                  ad.wiener_filter_mse(R_white_signal, sigma_n2, R_ad_w, M))

    # Singular noise (sigma_n2=0) emits warning but does not crash
    expect_warning(c, "wiener_filter_mse sigma_n2=0 warns",
                   lambda: ad.wiener_filter_mse(R, 0.0, R_ad, M))
    expect_warning(c, "oracle_wiener_mse sigma_n2=0 warns",
                   lambda: ad.oracle_wiener_mse(R, 0.0, M))

    # Shape mismatches
    expect_exception(c, "wiener_filter_mse R_signal shape mismatch",
                     lambda: ad.wiener_filter_mse(np.eye(8), 0.1, R_ad, M))
    expect_exception(c, "wiener_filter_mse R_hat shape mismatch",
                     lambda: ad.wiener_filter_mse(R, 0.1, np.eye(8), M))

    # Largest M sanity test (M=128)
    M_big = 128
    R_big = ad.circulant_ar1(M_big, 0.9)
    Xb = ad.sample_signal(R_big, 1, rng)
    R_ad_b = ad.cyclic_group_averaged_covariance(Xb)
    expect_finite(c, "wiener_filter_mse on M=128",
                  ad.wiener_filter_mse(R_big, 0.1, R_ad_b, M_big))

    # Longdouble precision pathway
    R_ld = ad.circulant_ar1(M, 0.9, dtype=np.longdouble)
    if R_ld.dtype == np.longdouble:
        Xld = ad.sample_signal(R_ld, 1, rng, dtype=np.longdouble)
        if Xld.dtype == np.longdouble:
            R_ad_ld = ad.cyclic_group_averaged_covariance(Xld)
            expect_finite(c, "wiener_filter_mse with longdouble",
                          ad.wiener_filter_mse(R_ld, 0.1, R_ad_ld, M))
        else:
            print("  SKIP  longdouble Wiener (sampling downcast to float64)")
    else:
        print("  SKIP  longdouble Wiener (no wider-than-double on this platform)")

    # Summary
    print(f"\nResults: {c.passed} passed, {c.failed} failed.")
    return 0 if c.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
