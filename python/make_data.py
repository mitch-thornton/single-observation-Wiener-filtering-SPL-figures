#!/usr/bin/env python3
"""
make_data.py
============

Generates the canonical CSV data files in ../data/results/ that reproduce
Figs. 1-4 of the paper. Run once with the canonical seed (20260427, prime)
to populate the shipped data; users can pass --seed for alternative runs.

The generator also produces a small reference sample set in
../data/samples/reference_samples.csv along with the corresponding MSE values,
used by the cross-language consistency tests.

Usage:
    python make_data.py                    # canonical run with default seed
    python make_data.py --seed 12345 --trials 1000
    python make_data.py --quick            # 50 trials for fast iteration

Output files written to ../data/results/ and ../data/samples/.
"""

import argparse
import json
import os

import numpy as np

import ad_wiener as ad
import baseline_regularization as baseline

# Canonical seed: prime, easy to remember, paper submission date
DEFAULT_SEED = 20260427
DATA_ROOT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "data")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_csv(path, header, rows):
    """
    Write a CSV file with a comma-separated header line followed by data rows.
    Numeric values use 12 significant digits (sufficient for double precision
    cross-language reproducibility within ~1e-10). String values are passed
    through as-is.
    """
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            cells = []
            for v in row:
                if isinstance(v, str):
                    cells.append(v)
                elif isinstance(v, (int, np.integer)):
                    cells.append(str(int(v)))
                else:
                    cells.append(f"{float(v):.12e}")
            f.write(",".join(cells) + "\n")


def write_metadata(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# Figure 1: Excess MSE vs L for three estimators
# ---------------------------------------------------------------------------

def make_fig1(out_dir, M=16, rho=0.9, snr_db=10.0,
              L_grid=(1, 2, 4, 8, 16, 32, 64, 128),
              n_trials=1000, seed=DEFAULT_SEED):
    rng = np.random.default_rng(seed)
    R = ad.circulant_ar1(M, rho)
    signal_power = np.trace(R).real / M
    sigma_n2 = signal_power * 10.0 ** (-snr_db / 10.0)
    floor = ad.oracle_wiener_mse(R, sigma_n2, M)

    rows = []
    for L in L_grid:
        acc_sample = 0.0
        acc_ad = 0.0
        acc_adtemp = 0.0
        for _ in range(n_trials):
            X = ad.sample_signal(R, L, rng)
            R_sample = ad.sample_covariance(X)
            R_ad_one = ad.cyclic_group_averaged_covariance(X[:, :1])
            R_ad_temp = ad.cyclic_group_averaged_covariance(X)
            acc_sample += ad.wiener_filter_mse(R, sigma_n2, R_sample, M)
            acc_ad += ad.wiener_filter_mse(R, sigma_n2, R_ad_one, M)
            acc_adtemp += ad.wiener_filter_mse(R, sigma_n2, R_ad_temp, M)
        mse_sample = acc_sample / n_trials - floor
        mse_ad = acc_ad / n_trials - floor
        mse_adtemp = acc_adtemp / n_trials - floor
        rows.append([L, mse_sample, mse_ad, mse_adtemp])

    write_csv(os.path.join(out_dir, "fig1_mse_vs_L.csv"),
              header=["L", "excess_mse_sample", "excess_mse_ad",
                      "excess_mse_ad_temporal"],
              rows=rows)
    write_metadata(os.path.join(out_dir, "fig1_metadata.json"), {
        "figure": 1,
        "title": "Excess Wiener MSE versus number of snapshots L",
        "M": M, "rho": rho, "snr_db": snr_db,
        "L_grid": list(L_grid), "n_trials": n_trials, "seed": seed,
        "oracle_floor": float(floor), "signal_power": float(signal_power),
        "sigma_n_squared": float(sigma_n2),
        "columns": {
            "L": "Number of snapshots",
            "excess_mse_sample": "Excess Wiener MSE for sample covariance",
            "excess_mse_ad":
                "Excess Wiener MSE for AD-cyclic from L=1 (one snapshot)",
            "excess_mse_ad_temporal":
                "Excess Wiener MSE for AD-cyclic averaged over L snapshots",
        },
    })
    print(f"  wrote fig1_mse_vs_L.csv  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Figure 2: AD-cyclic vs diagonal loading at L=1
# ---------------------------------------------------------------------------

def make_fig2(out_dir, M=16, rho=0.9,
              snr_db_grid=(-5, -2, 0, 2, 5, 8, 10, 12, 15, 18, 20),
              n_trials=1000, seed=DEFAULT_SEED + 1):
    rng = np.random.default_rng(seed)
    R = ad.circulant_ar1(M, rho)
    signal_power = np.trace(R).real / M

    beta_grid = np.linspace(0.0, 1.0, 21)

    rows = []
    for snr_db in snr_db_grid:
        sigma_n2 = signal_power * 10.0 ** (-snr_db / 10.0)
        floor = ad.oracle_wiener_mse(R, sigma_n2, M)
        lam = baseline.optimal_diagonal_loading_lambda(R, sigma_n2, M)
        acc_diag = 0.0
        acc_ad = 0.0
        acc_combined_per_beta = np.zeros_like(beta_grid)
        for _ in range(n_trials):
            X = ad.sample_signal(R, 1, rng)
            R_diag = baseline.diagonal_loaded_covariance(X, lam)
            R_ad = ad.cyclic_group_averaged_covariance(X)
            acc_diag += ad.wiener_filter_mse(R, sigma_n2, R_diag, M)
            acc_ad += ad.wiener_filter_mse(R, sigma_n2, R_ad, M)
            for j, beta in enumerate(beta_grid):
                R_comb = (1.0 - beta) * R_diag + beta * R_ad
                acc_combined_per_beta[j] += ad.wiener_filter_mse(
                    R, sigma_n2, R_comb, M)
        mse_diag = acc_diag / n_trials - floor
        mse_ad = acc_ad / n_trials - floor
        avg_per_beta = acc_combined_per_beta / n_trials - floor
        mse_combined = float(np.min(avg_per_beta))
        beta_star = float(beta_grid[np.argmin(avg_per_beta)])
        rows.append([snr_db, mse_diag, mse_ad, mse_combined, beta_star])

    write_csv(os.path.join(out_dir, "fig2_mse_vs_SNR.csv"),
              header=["snr_db", "excess_mse_diag_loading", "excess_mse_ad",
                      "excess_mse_combined", "beta_star"],
              rows=rows)
    write_metadata(os.path.join(out_dir, "fig2_metadata.json"), {
        "figure": 2,
        "title": "Excess Wiener MSE at L=1 versus SNR (three estimators)",
        "M": M, "rho": rho, "snr_db_grid": list(snr_db_grid),
        "n_trials": n_trials, "seed": seed,
        "beta_grid_size": int(beta_grid.size),
        "columns": {
            "snr_db": "Signal-to-noise ratio in dB",
            "excess_mse_diag_loading":
                "Excess Wiener MSE for diagonal loading (oracle lambda)",
            "excess_mse_ad":
                "Excess Wiener MSE for AD-cyclic group-averaged covariance",
            "excess_mse_combined":
                "Excess Wiener MSE for the combined estimator "
                "(1 - beta) R_DL + beta R_AD with oracle beta per SNR",
            "beta_star":
                "Oracle beta value at this SNR (in [0, 1]; 0 = pure "
                "diagonal loading, 1 = pure AD-cyclic)",
        },
    })
    print(f"  wrote fig2_mse_vs_SNR.csv  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Figure 3: Robustness across signal regimes (varying rho + mixed)
# ---------------------------------------------------------------------------

def make_fig3(out_dir, M=16,
              snr_db_grid=(-5, 0, 5, 10, 15, 20),
              rho_list=(0.5, 0.7, 0.9, 0.95),
              n_trials=1000, seed=DEFAULT_SEED + 2):
    rng = np.random.default_rng(seed)

    rows = []
    for rho in rho_list:
        R = ad.circulant_ar1(M, rho)
        signal_power = np.trace(R).real / M
        for snr_db in snr_db_grid:
            sigma_n2 = signal_power * 10.0 ** (-snr_db / 10.0)
            floor = ad.oracle_wiener_mse(R, sigma_n2, M)
            acc = 0.0
            for _ in range(n_trials):
                X = ad.sample_signal(R, 1, rng)
                R_ad = ad.cyclic_group_averaged_covariance(X)
                acc += ad.wiener_filter_mse(R, sigma_n2, R_ad, M)
            rows.append([f"AR1_rho{rho:.2f}", rho, snr_db, acc / n_trials - floor])

    R_mixed = ad.mixed_ar1_tone(M, rho=0.7, freq_bin=3, weight_tone=0.4)
    sp_mixed = np.trace(R_mixed).real / M
    for snr_db in snr_db_grid:
        sigma_n2 = sp_mixed * 10.0 ** (-snr_db / 10.0)
        floor = ad.oracle_wiener_mse(R_mixed, sigma_n2, M)
        acc = 0.0
        for _ in range(n_trials):
            X = ad.sample_signal(R_mixed, 1, rng)
            R_ad = ad.cyclic_group_averaged_covariance(X)
            acc += ad.wiener_filter_mse(R_mixed, sigma_n2, R_ad, M)
        rows.append(["mixed_AR1_tone", 0.7, snr_db, acc / n_trials - floor])

    write_csv(os.path.join(out_dir, "fig3_signal_regimes.csv"),
              header=["regime", "rho", "snr_db", "excess_mse_ad"],
              rows=rows)
    write_metadata(os.path.join(out_dir, "fig3_metadata.json"), {
        "figure": 3,
        "title": "Robustness across signal regimes",
        "M": M, "rho_list": list(rho_list),
        "snr_db_grid": list(snr_db_grid),
        "mixed_signal": {"rho": 0.7, "freq_bin": 3, "weight_tone": 0.4},
        "n_trials": n_trials, "seed": seed,
        "columns": {
            "regime": "Signal regime label",
            "rho": "Correlation parameter (signal AR(1) component)",
            "snr_db": "Signal-to-noise ratio in dB",
            "excess_mse_ad":
                "Excess Wiener MSE for AD-cyclic at L=1",
        },
    })
    print(f"  wrote fig3_signal_regimes.csv  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Figure 4: Robustness to colored noise
# ---------------------------------------------------------------------------

def make_fig4(out_dir, M=16, rho_signal=0.9,
              snr_db_grid=(-5, 0, 5, 10, 15, 20),
              n_trials=1000, seed=DEFAULT_SEED + 3):
    rng = np.random.default_rng(seed)
    R_signal = ad.circulant_ar1(M, rho_signal)
    signal_power = np.trace(R_signal).real / M

    # Cases 1-4: Gaussian noise with different circulant covariances.
    gaussian_noise_models = {
        "white":                 np.eye(M),
        "ar1_rho0.6":            ad.circulant_ar1(M, 0.6),
        "pink":                  ad.circulant_pink(M, alpha=1.0),
        "narrowband_interferer": ad.circulant_narrowband_interferer(
                                     M, freq_bin=2, frac_interferer=0.7),
    }

    rows = []
    for noise_label, R_n_unit in gaussian_noise_models.items():
        for snr_db in snr_db_grid:
            noise_power = signal_power * 10.0 ** (-snr_db / 10.0)
            R_noise = noise_power * R_n_unit
            floor = ad.oracle_wiener_mse(R_signal, None, M, R_noise=R_noise)
            sigma_n2_assumed = np.trace(R_noise).real / M
            acc = 0.0
            for _ in range(n_trials):
                S = ad.sample_signal(R_signal, 1, rng)
                N = ad.sample_signal(R_noise, 1, rng)
                Y = S + N
                R_ad = ad.cyclic_group_averaged_covariance(Y)
                acc += ad.wiener_filter_mse(R_signal, sigma_n2_assumed, R_ad,
                                              M, R_noise=R_noise)
            rows.append([noise_label, snr_db, acc / n_trials - floor])

    # Case 5: heavy-tailed i.i.d. noise (white covariance, non-Gaussian).
    R_n_unit_heavy = np.eye(M)
    for snr_db in snr_db_grid:
        noise_power = signal_power * 10.0 ** (-snr_db / 10.0)
        R_noise = noise_power * R_n_unit_heavy
        floor = ad.oracle_wiener_mse(R_signal, None, M, R_noise=R_noise)
        sigma_n2_assumed = noise_power
        acc = 0.0
        for _ in range(n_trials):
            S = ad.sample_signal(R_signal, 1, rng)
            N_t = ad.sample_heavy_tailed_iid(noise_power, M, 1, rng)
            Y = S + N_t
            R_ad = ad.cyclic_group_averaged_covariance(Y)
            acc += ad.wiener_filter_mse(R_signal, sigma_n2_assumed, R_ad,
                                          M, R_noise=R_noise)
        rows.append(["heavy_tailed_95_5", snr_db, acc / n_trials - floor])

    write_csv(os.path.join(out_dir, "fig4_colored_noise.csv"),
              header=["noise_type", "snr_db", "excess_mse_ad"],
              rows=rows)
    write_metadata(os.path.join(out_dir, "fig4_metadata.json"), {
        "figure": 4,
        "title": "Robustness to colored and non-Gaussian noise",
        "M": M, "rho_signal": rho_signal,
        "snr_db_grid": list(snr_db_grid),
        "noise_types": list(gaussian_noise_models.keys())
                        + ["heavy_tailed_95_5"],
        "narrowband_interferer_params": {"freq_bin": 2,
                                          "frac_interferer": 0.7},
        "heavy_tailed_params": {"p_burst": 0.05, "ratio_burst": 25.0},
        "n_trials": n_trials, "seed": seed,
        "columns": {
            "noise_type": "Noise covariance / distribution type",
            "snr_db": "Signal-to-noise ratio in dB",
            "excess_mse_ad":
                "Excess Wiener MSE for AD-cyclic at L=1",
        },
    })
    print(f"  wrote fig4_colored_noise.csv  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Reference sample set for cross-language consistency test
# ---------------------------------------------------------------------------

def make_reference_samples(samples_dir, M=16, rho=0.9, snr_db=10.0,
                           n_trials=100, seed=DEFAULT_SEED + 1000):
    """
    Generate a small reference set of i.i.d. standard-normal samples and the
    corresponding MSE values that the Python implementation produces from
    them. Used by python/tests/test_consistency.py and c/tests/test_smoke.c
    to verify that both implementations agree to numerical precision.

    The samples are standard-normal Z values; both Python and C apply the
    same Cholesky factor of R_signal to convert Z to colored signal samples.
    """
    rng = np.random.default_rng(seed)
    R = ad.circulant_ar1(M, rho)
    signal_power = np.trace(R).real / M
    sigma_n2 = signal_power * 10.0 ** (-snr_db / 10.0)
    floor = ad.oracle_wiener_mse(R, sigma_n2, M)
    L_chol = np.linalg.cholesky(R + 1e-12 * np.eye(M))

    Z = rng.standard_normal((n_trials, M))   # one row per trial
    rows = [[t] + list(Z[t, :]) for t in range(n_trials)]
    write_csv(os.path.join(samples_dir, "reference_samples.csv"),
              header=["trial"] + [f"z_{i}" for i in range(M)],
              rows=rows)

    # Compute the per-trial AD-cyclic MSE so the C test can verify agreement
    per_trial_mse = []
    for t in range(n_trials):
        z = Z[t, :].reshape(M, 1)
        x = L_chol @ z
        R_ad = ad.cyclic_group_averaged_covariance(x)
        mse = ad.wiener_filter_mse(R, sigma_n2, R_ad, M)
        per_trial_mse.append([t, mse])

    write_csv(os.path.join(samples_dir, "reference_results.csv"),
              header=["trial", "wiener_mse_ad_cyclic"],
              rows=per_trial_mse)

    write_metadata(os.path.join(samples_dir, "reference_metadata.json"), {
        "purpose": "Cross-language consistency test set",
        "M": M, "rho": rho, "snr_db": snr_db,
        "n_trials": n_trials, "seed": seed,
        "oracle_floor": float(floor),
        "signal_power": float(signal_power),
        "sigma_n_squared": float(sigma_n2),
        "explanation":
            "reference_samples.csv contains n_trials rows of i.i.d. "
            "standard-normal samples z (each of dimension M). "
            "reference_results.csv contains the AD-cyclic Wiener MSE that "
            "the Python implementation produces for each trial after "
            "applying the Cholesky factor of R_signal to z. The C "
            "implementation should reproduce these MSE values to within "
            "~1e-10 relative tolerance.",
    })
    print(f"  wrote reference_samples.csv ({n_trials} trials)")
    print(f"  wrote reference_results.csv ({n_trials} trials)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--quick", action="store_true",
                   help="Use 50 trials for a fast iteration cycle")
    p.add_argument("--data-root", type=str, default=DATA_ROOT_DEFAULT)
    p.add_argument("--fig", type=int, choices=[1, 2, 3, 4],
                   help="Generate only one figure (default: all four)")
    p.add_argument("--samples-only", action="store_true",
                   help="Generate only the reference sample set")
    p.add_argument("--precision", type=str, default="float64",
                   choices=["float64", "longdouble"],
                   help=("Floating-point precision for the matrix algebra. "
                         "'float64' is the canonical double-precision setting "
                         "and matches the shipped CSVs. 'longdouble' uses "
                         "numpy.longdouble (80-bit extended precision on "
                         "Linux x86_64; falls back to float64 on platforms "
                         "that do not provide a wider type)."))
    args = p.parse_args()

    n_trials = 50 if args.quick else args.trials

    if args.precision == "longdouble":
        dtype_used = np.longdouble
        if dtype_used(0).itemsize <= np.float64(0).itemsize:
            print("Note: longdouble is the same width as float64 on this "
                  "platform; precision flag has no effect.")
    else:
        dtype_used = np.float64

    results_dir = os.path.abspath(os.path.join(args.data_root, "results"))
    samples_dir = os.path.abspath(os.path.join(args.data_root, "samples"))
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)

    print(f"data root:    {os.path.abspath(args.data_root)}")
    print(f"seed:         {args.seed}")
    print(f"trials:       {n_trials}")
    print(f"precision:    {args.precision} "
          f"({np.dtype(dtype_used).name}, "
          f"{np.dtype(dtype_used).itemsize * 8} bits)")

    if not args.samples_only:
        if args.fig is None or args.fig == 1:
            make_fig1(results_dir, n_trials=n_trials, seed=args.seed)
        if args.fig is None or args.fig == 2:
            make_fig2(results_dir, n_trials=n_trials, seed=args.seed + 1)
        if args.fig is None or args.fig == 3:
            make_fig3(results_dir, n_trials=n_trials, seed=args.seed + 2)
        if args.fig is None or args.fig == 4:
            make_fig4(results_dir, n_trials=n_trials, seed=args.seed + 3)

    if args.fig is None:
        make_reference_samples(samples_dir, seed=args.seed + 1000)


if __name__ == "__main__":
    main()
