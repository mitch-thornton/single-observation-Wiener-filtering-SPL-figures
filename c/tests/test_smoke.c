/*
 * test_smoke.c
 *
 * Corner-case smoke test for the C reference implementation. Builds as a
 * separate executable. Stops on the first failure with a nonzero exit code.
 *
 * Build via the Makefile (`make test_smoke`); run as `./test_smoke`.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ad_wiener.h"

static int n_pass = 0;
static int n_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { printf("  PASS  %s\n", name); n_pass++; } \
    else { printf("  FAIL  %s\n", name); n_fail++; } \
} while (0)

static int finite(double x) { return isfinite(x); }

static int matrix_finite(const double *R, int M) {
    for (int i = 0; i < M * M; i++) if (!isfinite(R[i])) return 0;
    return 1;
}

int main(void) {
    /* Smallest meaningful M */
    {
        double R[2 * 2];
        ad_circulant_ar1(2, 0.5, R);
        CHECK(matrix_finite(R, 2) && fabs(R[0] - 1.0) < 1e-12,
              "circulant_ar1 M=2 rho=0.5");
    }

    /* White-signal AR(1) at rho=0 */
    {
        double R[4 * 4];
        ad_circulant_ar1(4, 0.0, R);
        int ok = 1;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                if (i == j ? fabs(R[i*4+j] - 1.0) > 1e-12
                            : fabs(R[i*4+j]) > 1e-12) ok = 0;
        CHECK(ok, "circulant_ar1 rho=0 produces identity");
    }

    /* Larger M */
    {
        double R[128 * 128];
        ad_circulant_ar1(128, 0.7, R);
        CHECK(matrix_finite(R, 128), "circulant_ar1 M=128");
    }

    /* Pink at boundary alphas */
    {
        double R[16 * 16];
        ad_circulant_pink(16, 0.0, 1e-3, R);
        CHECK(matrix_finite(R, 16) && fabs(R[0] - 1.0) < 1e-12,
              "circulant_pink alpha=0");
        ad_circulant_pink(16, 2.0, 1e-3, R);
        CHECK(matrix_finite(R, 16) && fabs(R[0] - 1.0) < 1e-12,
              "circulant_pink alpha=2");
    }

    /* Mixed at weight boundaries */
    {
        double R[16 * 16];
        ad_mixed_ar1_tone(16, 0.7, 3, 0.0, R);
        CHECK(matrix_finite(R, 16), "mixed weight_tone=0");
        ad_mixed_ar1_tone(16, 0.7, 3, 1.0, R);
        CHECK(matrix_finite(R, 16), "mixed weight_tone=1");
        ad_mixed_ar1_tone(16, 0.7, 0, 0.3, R);
        CHECK(matrix_finite(R, 16), "mixed freq_bin=0");
        ad_mixed_ar1_tone(16, 0.7, 15, 0.3, R);
        CHECK(matrix_finite(R, 16), "mixed freq_bin=M-1");
    }

    /* Wiener MSE pipeline (deterministic input: a single all-ones snapshot) */
    {
        int M = 16;
        double R[16 * 16], R_ad[16 * 16], x[16];
        for (int i = 0; i < M; i++) x[i] = 1.0;
        ad_circulant_ar1(M, 0.9, R);
        ad_cyclic_group_averaged_covariance(M, 1, x, R_ad);
        double mse = ad_wiener_filter_mse(M, R, 0.1, R_ad, NULL);
        double floor = ad_oracle_wiener_mse(M, R, 0.1, NULL);
        CHECK(finite(mse) && finite(floor) && mse > 0 && floor > 0,
              "wiener_filter_mse pipeline on ones-vector input");
    }

    /* Wiener MSE at extreme SNRs */
    {
        int M = 16;
        double R[16 * 16], R_ad[16 * 16], x[16];
        for (int i = 0; i < M; i++) x[i] = (i % 2 == 0) ? 1.0 : -1.0;
        ad_circulant_ar1(M, 0.9, R);
        ad_cyclic_group_averaged_covariance(M, 1, x, R_ad);
        double mse_lo = ad_wiener_filter_mse(M, R, 1000.0, R_ad, NULL);
        double mse_hi = ad_wiener_filter_mse(M, R, 1e-6, R_ad, NULL);
        CHECK(finite(mse_lo) && finite(mse_hi) && mse_lo > 0 && mse_hi > 0,
              "wiener_filter_mse at extreme SNRs (1000.0 and 1e-6)");
    }

    /* Diagonal loading at lambda=0 with L<M (should warn but not crash) */
    {
        int M = 16;
        double X[16];
        for (int i = 0; i < M; i++) X[i] = 0.1 * (double)i;
        double R_diag[16 * 16];
        printf("  (next line should be a stderr warning from "
               "diagonal_loaded with lambda=0)\n");
        ad_diagonal_loaded_covariance(M, 1, X, 0.0, R_diag);
        CHECK(matrix_finite(R_diag, M),
              "diagonal_loaded lambda=0 L<M does not crash");
    }

    /* Optimal diagonal loading lambda */
    {
        int M = 16;
        double R[16 * 16];
        ad_circulant_ar1(M, 0.9, R);
        double lam = ad_optimal_diagonal_loading_lambda(M, R, 0.1);
        CHECK(finite(lam) && lam > 0,
              "ad_optimal_diagonal_loading_lambda finite and positive");
    }

    /* Cholesky factors a positive-definite matrix successfully */
    {
        int M = 16;
        double R[16 * 16], L[16 * 16];
        ad_circulant_ar1(M, 0.5, R);
        int rc = ad_cholesky(M, R, L);
        CHECK(rc == 0, "cholesky on circulant_ar1 succeeds");
    }

    /* Bad-input rejection: these should print stderr but not crash. */
    {
        printf("  (next four lines should be stderr error messages from "
               "validation)\n");
        double R[1];
        ad_circulant_ar1(0, 0.5, R);
        ad_circulant_ar1(4, 1.0, R);
        ad_circulant_pink(4, -1.0, 1e-3, R);
        ad_mixed_ar1_tone(4, 0.7, 5, 0.3, R);
        CHECK(1, "validation prints to stderr without crashing");
    }

    printf("\nResults: %d passed, %d failed.\n", n_pass, n_fail);
    return (n_fail == 0) ? 0 : 1;
}
