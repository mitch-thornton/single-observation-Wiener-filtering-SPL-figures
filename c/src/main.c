/*
 * main.c
 *
 * Command-line entry point for the C reference implementation. Two modes:
 *
 *   ad_wiener test
 *     Runs the cross-language consistency test: reads
 *     ../data/samples/reference_samples.csv (canonical i.i.d. standard-normal
 *     draws), applies the Cholesky factor of the canonical R_signal, computes
 *     the AD-cyclic Wiener MSE for each trial, and compares to the values in
 *     ../data/samples/reference_results.csv. Prints PASS/FAIL with the
 *     maximum absolute difference observed.
 *
 *   ad_wiener fig2
 *     Reproduces Fig. 2 (excess Wiener MSE at L=1 versus SNR for AD-cyclic
 *     and diagonal loading). This requires a deterministic PRNG, which the
 *     C implementation does not ship; instead it reads sample data from
 *     reference_samples.csv (the same data the test uses) and produces an
 *     SNR sweep at the canonical sample set, writing the result to
 *     fig2_c_output.csv. Useful as a sanity check that the full Wiener
 *     pipeline runs end-to-end in C.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ad_wiener.h"

#define M_DIM 16

static int run_test(const char *samples_path, const char *results_path) {
    int n_rows_s, n_cols_s, n_rows_r, n_cols_r;
    double *samples = NULL, *results = NULL;
    if (ad_read_csv(samples_path, 1, &n_rows_s, &n_cols_s, &samples) != 0) {
        return 1;
    }
    if (ad_read_csv(results_path, 1, &n_rows_r, &n_cols_r, &results) != 0) {
        free(samples);
        return 2;
    }
    if (n_rows_s != n_rows_r) {
        fprintf(stderr,
                "row count mismatch: samples %d vs results %d\n",
                n_rows_s, n_rows_r);
        free(samples); free(results);
        return 3;
    }
    /* samples columns: trial, z_0, ..., z_{M-1}  (M+1 cols total) */
    /* results columns: trial, wiener_mse_ad_cyclic                 */
    if (n_cols_s != M_DIM + 1) {
        fprintf(stderr, "samples: expected %d cols, got %d\n",
                M_DIM + 1, n_cols_s);
        free(samples); free(results);
        return 4;
    }

    /* Canonical signal model: M=16, rho=0.9, SNR=10 dB. */
    double rho = 0.9;
    double snr_db = 10.0;
    double R_signal[M_DIM * M_DIM];
    ad_circulant_ar1(M_DIM, rho, R_signal);

    /* signal_power = trace(R)/M = 1.0 here. */
    double signal_power = 0.0;
    for (int i = 0; i < M_DIM; i++) signal_power += R_signal[i * M_DIM + i];
    signal_power /= (double)M_DIM;
    double sigma_n2 = signal_power * pow(10.0, -snr_db / 10.0);

    double L_chol[M_DIM * M_DIM];
    if (ad_cholesky(M_DIM, R_signal, L_chol) != 0) {
        fprintf(stderr, "Cholesky failed\n");
        free(samples); free(results);
        return 5;
    }

    double max_abs_diff = 0.0;
    int n_trials = n_rows_s;
    for (int t = 0; t < n_trials; t++) {
        /* Extract z (skip the trial-index column at position 0). */
        double z[M_DIM], x[M_DIM];
        for (int i = 0; i < M_DIM; i++) {
            z[i] = samples[(size_t)t * (size_t)n_cols_s + (size_t)(i + 1)];
        }
        ad_apply_cholesky(M_DIM, L_chol, z, x);

        /* AD-cyclic from one snapshot. */
        double R_ad[M_DIM * M_DIM];
        ad_cyclic_group_averaged_covariance(M_DIM, 1, x, R_ad);

        double mse_c = ad_wiener_filter_mse(M_DIM, R_signal, sigma_n2,
                                              R_ad, NULL);
        double mse_python =
            results[(size_t)t * (size_t)n_cols_r + 1];
        double diff = fabs(mse_c - mse_python);
        if (diff > max_abs_diff) max_abs_diff = diff;
    }

    free(samples);
    free(results);

    double tol = 1e-10;
    printf("Cross-language consistency test\n");
    printf("  trials:           %d\n", n_trials);
    printf("  max |C - Python|: %.3e\n", max_abs_diff);
    printf("  tolerance:        %.3e\n", tol);
    if (max_abs_diff < tol) {
        printf("  result:           PASS\n");
        return 0;
    } else {
        printf("  result:           FAIL\n");
        return 10;
    }
}

static int run_fig2_demo(const char *samples_path, const char *out_path) {
    /* Read the reference samples (100 trials, M=16) and compute the AD-cyclic
     * MSE at SNR = -5, 0, 5, 10, 15, 20 dB, output as CSV. The same Cholesky
     * factor of R_signal is reused; only sigma_n2 changes per SNR point. */
    int n_rows_s, n_cols_s;
    double *samples = NULL;
    if (ad_read_csv(samples_path, 1, &n_rows_s, &n_cols_s, &samples) != 0) {
        return 1;
    }
    if (n_cols_s != M_DIM + 1) {
        fprintf(stderr, "samples: expected %d cols, got %d\n",
                M_DIM + 1, n_cols_s);
        free(samples);
        return 2;
    }

    double rho = 0.9;
    double R_signal[M_DIM * M_DIM];
    ad_circulant_ar1(M_DIM, rho, R_signal);
    double signal_power = 0.0;
    for (int i = 0; i < M_DIM; i++) signal_power += R_signal[i * M_DIM + i];
    signal_power /= (double)M_DIM;

    double L_chol[M_DIM * M_DIM];
    ad_cholesky(M_DIM, R_signal, L_chol);

    double snr_grid[] = {-5, 0, 5, 10, 15, 20};
    int n_snr = sizeof(snr_grid) / sizeof(snr_grid[0]);
    double *out = (double *)malloc(n_snr * 2 * sizeof(double));
    int n_trials = n_rows_s;

    for (int s = 0; s < n_snr; s++) {
        double snr_db = snr_grid[s];
        double sigma_n2 = signal_power * pow(10.0, -snr_db / 10.0);
        double floor = ad_oracle_wiener_mse(M_DIM, R_signal, sigma_n2, NULL);
        double acc = 0.0;
        for (int t = 0; t < n_trials; t++) {
            double z[M_DIM], x[M_DIM];
            for (int i = 0; i < M_DIM; i++) {
                z[i] = samples[(size_t)t * (size_t)n_cols_s + (size_t)(i + 1)];
            }
            ad_apply_cholesky(M_DIM, L_chol, z, x);
            double R_ad[M_DIM * M_DIM];
            ad_cyclic_group_averaged_covariance(M_DIM, 1, x, R_ad);
            acc += ad_wiener_filter_mse(M_DIM, R_signal, sigma_n2, R_ad, NULL);
        }
        out[s * 2 + 0] = snr_db;
        out[s * 2 + 1] = acc / (double)n_trials - floor;
        printf("  SNR = %5.1f dB  excess MSE (AD-cyclic) = %.6e\n",
               snr_db, out[s * 2 + 1]);
    }

    int rc = ad_write_csv(out_path, "snr_db,excess_mse_ad",
                           n_snr, 2, out);
    if (rc == 0) printf("  wrote %s\n", out_path);

    free(out);
    free(samples);
    return rc;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s test [samples.csv results.csv]\n"
            "  %s fig2 [samples.csv output.csv]\n"
            "\n"
            "Defaults if paths are omitted:\n"
            "  ../data/samples/reference_samples.csv\n"
            "  ../data/samples/reference_results.csv\n"
            "  fig2_c_output.csv (for fig2)\n",
            prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    const char *cmd = argv[1];
    const char *default_samples =
        "../data/samples/reference_samples.csv";
    const char *default_results =
        "../data/samples/reference_results.csv";

    if (strcmp(cmd, "test") == 0) {
        const char *s = (argc >= 3) ? argv[2] : default_samples;
        const char *r = (argc >= 4) ? argv[3] : default_results;
        return run_test(s, r);
    } else if (strcmp(cmd, "fig2") == 0) {
        const char *s = (argc >= 3) ? argv[2] : default_samples;
        const char *o = (argc >= 4) ? argv[3] : "fig2_c_output.csv";
        return run_fig2_demo(s, o);
    } else {
        usage(argv[0]);
        return 1;
    }
}
