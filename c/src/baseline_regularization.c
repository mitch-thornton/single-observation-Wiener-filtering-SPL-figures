/*
 * baseline_regularization.c
 *
 * Baseline covariance regularization methods used as comparison points for
 * the AD-cyclic estimator. Kept in a separate translation unit from
 * group_avg.c so that readers who want to compare AD-cyclic against an
 * alternative regularizer can drop in their own implementation by following
 * the function signatures in ad_wiener.h.
 *
 * Currently provided:
 *   - ad_diagonal_loaded_covariance: sample covariance plus lambda * I.
 *     This is the standard adaptive-array regularization technique;
 *     canonical reference: Carlson 1988.
 *   - ad_optimal_diagonal_loading_lambda: the lambda value that minimizes
 *     Frobenius distance from the population covariance under the canonical
 *     signal-plus-white-noise model used in Fig. 2.
 *
 * To add a new regularizer, follow the same pattern: take an M-by-Lcols
 * snapshot matrix X (row-major), produce an M-by-M positive-definite Rhat
 * (row-major), and document any extra parameters in the header.
 */

#include <stdio.h>
#include <stdlib.h>

#include "ad_wiener.h"

/* Forward declaration of ad_sample_covariance from group_avg.c. */
extern void ad_sample_covariance(int M, int Lcols, const double *X,
                                  double *Rhat);

void ad_diagonal_loaded_covariance(int M, int Lcols, const double *X,
                                    double lambda, double *Rhat) {
    if (M <= 0 || Lcols <= 0 || X == NULL || Rhat == NULL) {
        fprintf(stderr,
                "ad_diagonal_loaded_covariance: invalid arguments "
                "(M=%d, Lcols=%d, X=%p, Rhat=%p)\n",
                M, Lcols, (const void *)X, (void *)Rhat);
        return;
    }
    if (lambda < 0.0) {
        fprintf(stderr,
                "ad_diagonal_loaded_covariance: lambda must be non-negative; "
                "got %g\n", lambda);
        return;
    }
    if (lambda == 0.0 && Lcols < M) {
        fprintf(stderr,
                "ad_diagonal_loaded_covariance: warning: lambda=0 with "
                "Lcols=%d < M=%d will be rank-deficient\n",
                Lcols, M);
    }

    ad_sample_covariance(M, Lcols, X, Rhat);
    for (int i = 0; i < M; i++) {
        Rhat[i * M + i] += lambda;
    }
}

double ad_optimal_diagonal_loading_lambda(int M, const double *R_signal,
                                           double sigma_n2) {
    if (M <= 0 || R_signal == NULL) {
        fprintf(stderr,
                "ad_optimal_diagonal_loading_lambda: invalid arguments "
                "(M=%d, R_signal=%p)\n",
                M, (const void *)R_signal);
        return 0.0;
    }
    if (sigma_n2 < 0.0) {
        fprintf(stderr,
                "ad_optimal_diagonal_loading_lambda: sigma_n2 must be "
                "non-negative; got %g\n", sigma_n2);
        return 0.0;
    }
    double tr = 0.0;
    for (int i = 0; i < M; i++) tr += R_signal[i * M + i];
    return (tr + sigma_n2 * (double)M) / ((double)M * (double)M);
}
