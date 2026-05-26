/*
 * wiener.c
 *
 * Closed-form Wiener MSE, oracle Wiener MSE, and Cholesky-based sample
 * generation. Uses LAPACKE for the Cholesky factorization and the symmetric
 * positive-definite linear solve.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <lapacke.h>

#include "ad_wiener.h"

int ad_cholesky(int M, const double *R, double *Lout) {
    if (M <= 0 || R == NULL || Lout == NULL) {
        fprintf(stderr,
                "ad_cholesky: invalid arguments (M=%d, R=%p, Lout=%p)\n",
                M, (const void *)R, (void *)Lout);
        return -1000;
    }
    /* Copy R into Lout, add small ridge for numerical safety, then factor. */
    for (int i = 0; i < M * M; i++) Lout[i] = R[i];
    for (int i = 0; i < M; i++) Lout[i * M + i] += 1e-12;

    /* LAPACKE_dpotrf with row-major and 'L' (lower) returns L such that
     * R = L L^T; the upper triangle of the input is left untouched. */
    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', M, Lout, M);
    if (info != 0) return (int)info;

    /* Zero out the upper triangle so callers can safely treat Lout as a
     * pure lower-triangular matrix. */
    for (int i = 0; i < M; i++) {
        for (int j = i + 1; j < M; j++) {
            Lout[i * M + j] = 0.0;
        }
    }
    return 0;
}

void ad_apply_cholesky(int M, const double *L, const double *z, double *x) {
    /* x = L z. L is lower-triangular, row-major. */
    for (int i = 0; i < M; i++) {
        double s = 0.0;
        for (int j = 0; j <= i; j++) {
            s += L[i * M + j] * z[j];
        }
        x[i] = s;
    }
}

/* Solve A X = B in place: B is overwritten with X. A is M x M positive
 * definite (Cholesky-factorable), B is M x N. Both in row-major. */
static int posv_inplace(int M, int N, double *A, double *B) {
    return (int)LAPACKE_dposv(LAPACK_ROW_MAJOR, 'L', M, N, A, M, B, N);
}

/* Compute trace(A B) for two M x M matrices in row-major. */
static double trace_product(int M, const double *A, const double *B) {
    double t = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            t += A[i * M + j] * B[j * M + i];
        }
    }
    return t;
}

double ad_wiener_filter_mse(int M, const double *R_signal, double sigma_n2,
                             const double *R_hat, const double *R_noise) {
    if (M <= 0 || R_signal == NULL || R_hat == NULL) {
        fprintf(stderr,
                "ad_wiener_filter_mse: invalid arguments "
                "(M=%d, R_signal=%p, R_hat=%p)\n",
                M, (const void *)R_signal, (const void *)R_hat);
        return 0.0 / 0.0;
    }
    if (R_noise == NULL && sigma_n2 < 0.0) {
        fprintf(stderr,
                "ad_wiener_filter_mse: sigma_n2 must be non-negative when "
                "R_noise is NULL; got %g\n", sigma_n2);
        return 0.0 / 0.0;
    }
    /* Determine R_noise: white if NULL. */
    int free_Rnoise = 0;
    double *Rn = NULL;
    if (R_noise == NULL) {
        Rn = (double *)calloc(M * M, sizeof(double));
        for (int i = 0; i < M; i++) Rn[i * M + i] = sigma_n2;
        R_noise = Rn;
        free_Rnoise = 1;
    }

    /* sigma_n2_assumed = trace(R_noise) / M. */
    double sigma_n2_assumed = 0.0;
    for (int i = 0; i < M; i++) sigma_n2_assumed += R_noise[i * M + i];
    sigma_n2_assumed /= (double)M;

    /* Build A = R_hat + sigma_n2_assumed * I, B = R_hat. Solve A W^T = B
     * (so W^T = A^{-1} B), then W = (A^{-1} B)^T = B^T A^{-T} = B^T A^{-1}
     * since A is symmetric. We want W = R_hat A^{-1}. */
    double *A = (double *)malloc(M * M * sizeof(double));
    double *B = (double *)malloc(M * M * sizeof(double));
    for (int i = 0; i < M * M; i++) {
        A[i] = R_hat[i];
        B[i] = R_hat[i];
    }
    for (int i = 0; i < M; i++) A[i * M + i] += sigma_n2_assumed;

    /* Solve A X = B (X = A^{-1} B). Then W = X^T (since A symmetric
     * positive-definite). */
    int info = posv_inplace(M, M, A, B);
    if (info != 0) {
        if (free_Rnoise) free(Rn);
        free(A); free(B);
        return -1.0;
    }
    /* B is now A^{-1} R_hat (row-major). Take its transpose into W. */
    double *W = (double *)malloc(M * M * sizeof(double));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            W[i * M + j] = B[j * M + i];
        }
    }

    /* MSE = (1/M) * trace((W - I) R_signal (W - I)^T + W R_noise W^T). */
    double *WI = (double *)malloc(M * M * sizeof(double));
    for (int i = 0; i < M * M; i++) WI[i] = W[i];
    for (int i = 0; i < M; i++) WI[i * M + i] -= 1.0;

    /* term1 = WI R_signal WI^T. Compute T = WI R_signal, then term1 trace
     * via trace(T WI^T) = trace(WI^T T)... easier: compute T = WI R_signal,
     * then term1_trace = sum_{i,j} T[i,j] * WI[i,j]. */
    double *T = (double *)malloc(M * M * sizeof(double));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            double s = 0.0;
            for (int k = 0; k < M; k++) {
                s += WI[i * M + k] * R_signal[k * M + j];
            }
            T[i * M + j] = s;
        }
    }
    double term1 = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            term1 += T[i * M + j] * WI[i * M + j];
        }
    }
    /* term2 = trace(W R_noise W^T). T2 = W R_noise, then sum T2[i,j]*W[i,j]. */
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            double s = 0.0;
            for (int k = 0; k < M; k++) {
                s += W[i * M + k] * R_noise[k * M + j];
            }
            T[i * M + j] = s;
        }
    }
    double term2 = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            term2 += T[i * M + j] * W[i * M + j];
        }
    }
    double mse = (term1 + term2) / (double)M;

    free(W); free(WI); free(T); free(A); free(B);
    if (free_Rnoise) free(Rn);
    (void)trace_product;  /* silence unused warning */
    return mse;
}

double ad_oracle_wiener_mse(int M, const double *R_signal, double sigma_n2,
                             const double *R_noise) {
    if (M <= 0 || R_signal == NULL) {
        fprintf(stderr,
                "ad_oracle_wiener_mse: invalid arguments "
                "(M=%d, R_signal=%p)\n",
                M, (const void *)R_signal);
        return 0.0 / 0.0;
    }
    if (R_noise == NULL && sigma_n2 < 0.0) {
        fprintf(stderr,
                "ad_oracle_wiener_mse: sigma_n2 must be non-negative when "
                "R_noise is NULL; got %g\n", sigma_n2);
        return 0.0 / 0.0;
    }
    int free_Rnoise = 0;
    double *Rn = NULL;
    if (R_noise == NULL) {
        Rn = (double *)calloc(M * M, sizeof(double));
        for (int i = 0; i < M; i++) Rn[i * M + i] = sigma_n2;
        R_noise = Rn;
        free_Rnoise = 1;
    }
    /* W* = R_signal (R_signal + R_noise)^{-1}. MSE = (1/M) trace((I - W*) R_signal). */
    double *A = (double *)malloc(M * M * sizeof(double));
    double *B = (double *)malloc(M * M * sizeof(double));
    for (int i = 0; i < M * M; i++) {
        A[i] = R_signal[i] + R_noise[i];
        B[i] = R_signal[i];
    }
    int info = posv_inplace(M, M, A, B);
    if (info != 0) {
        free(A); free(B);
        if (free_Rnoise) free(Rn);
        return -1.0;
    }
    /* B is now (R_s + R_n)^{-1} R_s. W* = B^T. (I - W*) = I - B^T. */
    /* trace((I - W*) R_signal) = trace(R_signal) - trace(W* R_signal)
     *                          = trace(R_signal) - trace(B^T R_signal)
     *                          = trace(R_signal) - sum_{i,j} B[j,i] R_signal[i,j]
     *                          = trace(R_signal) - sum_{i,j} B[j,i] R_signal[i,j]. */
    double tr_R = 0.0;
    for (int i = 0; i < M; i++) tr_R += R_signal[i * M + i];
    double tr_WR = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            /* W*[i,j] = B[j,i]; trace(W* R_s) = sum_{i,k} W*[i,k] R_s[k,i]
             *                                = sum_{i,k} B[k,i] R_s[k,i]. */
            tr_WR += B[i * M + j] * R_signal[i * M + j];
        }
    }
    double mse = (tr_R - tr_WR) / (double)M;

    free(A); free(B);
    if (free_Rnoise) free(Rn);
    return mse;
}
