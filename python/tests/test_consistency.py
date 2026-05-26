#!/usr/bin/env python3
"""
test_consistency.py
===================

Verifies that the Python reference implementation reproduces the values in
../../data/samples/reference_results.csv when applied to the samples in
../../data/samples/reference_samples.csv. This is the Python counterpart to
c/main.c's `test` command; passing both tests confirms that the two
implementations agree.

Tolerance: 1e-12 absolute (the same data should reproduce exactly up to
floating-point round-off in Cholesky and FFT).
"""

import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ad_wiener as ad

DATA_ROOT = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "samples"))


def load_csv_floats(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            rows.append([float(v) for v in row])
    return np.array(rows)


def main():
    M = 16
    rho = 0.9
    snr_db = 10.0
    R = ad.circulant_ar1(M, rho)
    signal_power = np.trace(R) / M
    sigma_n2 = signal_power * 10.0 ** (-snr_db / 10.0)
    L_chol = np.linalg.cholesky(R + 1e-12 * np.eye(M))

    samples_path = os.path.join(DATA_ROOT, "reference_samples.csv")
    results_path = os.path.join(DATA_ROOT, "reference_results.csv")

    samples = load_csv_floats(samples_path)
    results = load_csv_floats(results_path)
    assert samples.shape[0] == results.shape[0]
    n_trials = samples.shape[0]

    diffs = []
    for t in range(n_trials):
        z = samples[t, 1:].reshape(M, 1)
        x = L_chol @ z
        R_ad = ad.cyclic_group_averaged_covariance(x)
        mse = ad.wiener_filter_mse(R, sigma_n2, R_ad, M)
        diffs.append(abs(mse - results[t, 1]))

    max_diff = max(diffs)
    tol = 1e-12
    print("Python self-consistency test")
    print(f"  trials:                    {n_trials}")
    print(f"  max |computed - shipped|:  {max_diff:.3e}")
    print(f"  tolerance:                 {tol:.3e}")
    if max_diff < tol:
        print("  result:                    PASS")
        return 0
    else:
        print("  result:                    FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
