/*
 * covariance.c
 *
 * Signal covariance generators: circulant AR(1), pink (1/f^alpha), and
 * mixed AR(1) + tone. All produce real symmetric circulant matrices in
 * M x M row-major storage. Each function validates its inputs and prints
 * a diagnostic to stderr on bad arguments.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fftw3.h>

#include "ad_wiener.h"

static void circulant_from_row(int M, const double *row, double *R) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            int k = (j - i + M) % M;
            R[i * M + j] = row[k];
        }
    }
}

void ad_circulant_ar1(int M, double rho, double *R) {
    if (M <= 0 || R == NULL) {
        fprintf(stderr, "ad_circulant_ar1: invalid arguments (M=%d, R=%p)\n",
                M, (void *)R);
        return;
    }
    if (!isfinite(rho)) {
        fprintf(stderr, "ad_circulant_ar1: rho must be finite; got %g\n", rho);
        return;
    }
    if (fabs(rho) >= 1.0) {
        fprintf(stderr,
                "ad_circulant_ar1: |rho| must be < 1; got %g (covariance is "
                "not positive definite)\n", rho);
        return;
    }
    if (fabs(rho) > 0.999) {
        fprintf(stderr,
                "ad_circulant_ar1: warning: rho=%g is very close to unity; "
                "covariance is poorly conditioned\n", rho);
    }

    double *row = (double *)malloc((size_t)M * sizeof(double));
    if (!row) {
        fprintf(stderr, "ad_circulant_ar1: malloc failed for M=%d\n", M);
        return;
    }
    for (int k = 0; k < M; k++) {
        int d = k < (M - k) ? k : (M - k);
        row[k] = pow(rho, (double)d);
    }
    circulant_from_row(M, row, R);
    free(row);
}

void ad_circulant_pink(int M, double alpha, double eps, double *R) {
    if (M <= 0 || R == NULL) {
        fprintf(stderr, "ad_circulant_pink: invalid arguments (M=%d, R=%p)\n",
                M, (void *)R);
        return;
    }
    if (!isfinite(alpha) || alpha < 0.0) {
        fprintf(stderr,
                "ad_circulant_pink: alpha must be finite and non-negative; "
                "got %g\n", alpha);
        return;
    }
    if (alpha > 4.0) {
        fprintf(stderr,
                "ad_circulant_pink: warning: alpha=%g is unusually large; "
                "the resulting covariance may be ill-conditioned\n", alpha);
    }
    if (eps <= 0.0) {
        fprintf(stderr,
                "ad_circulant_pink: eps must be strictly positive; got %g\n",
                eps);
        return;
    }

    double *psd = (double *)malloc((size_t)M * sizeof(double));
    if (!psd) {
        fprintf(stderr, "ad_circulant_pink: malloc failed for M=%d\n", M);
        return;
    }
    for (int k = 0; k < M; k++) {
        int d = k < (M - k) ? k : (M - k);
        double f = (double)d / (double)M;
        psd[k] = 1.0 / (pow(f, alpha) + eps);
    }
    psd[0] = psd[1];

    fftw_complex *spectrum = fftw_alloc_complex(M);
    fftw_complex *autocorr = fftw_alloc_complex(M);
    if (!spectrum || !autocorr) {
        fprintf(stderr,
                "ad_circulant_pink: FFTW allocation failed for M=%d\n", M);
        free(psd);
        if (spectrum) fftw_free(spectrum);
        if (autocorr) fftw_free(autocorr);
        return;
    }
    for (int k = 0; k < M; k++) {
        spectrum[k][0] = psd[k];
        spectrum[k][1] = 0.0;
    }
    fftw_plan plan = fftw_plan_dft_1d(M, spectrum, autocorr,
                                       FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(plan);
    fftw_destroy_plan(plan);

    double *row = (double *)malloc((size_t)M * sizeof(double));
    if (!row) {
        fprintf(stderr, "ad_circulant_pink: malloc failed (row) for M=%d\n",
                M);
        free(psd); fftw_free(spectrum); fftw_free(autocorr);
        return;
    }
    for (int k = 0; k < M; k++) {
        row[k] = autocorr[k][0] / (double)M;
    }
    double diag = row[0];
    if (diag <= 0.0) {
        fprintf(stderr,
                "ad_circulant_pink: produced non-positive diagonal (%g); "
                "check alpha and eps\n", diag);
        free(row); free(psd); fftw_free(spectrum); fftw_free(autocorr);
        return;
    }
    for (int k = 0; k < M; k++) row[k] /= diag;
    circulant_from_row(M, row, R);

    free(row);
    free(psd);
    fftw_free(spectrum);
    fftw_free(autocorr);
}

void ad_mixed_ar1_tone(int M, double rho, int freq_bin, double weight_tone,
                       double *R) {
    if (M <= 0 || R == NULL) {
        fprintf(stderr,
                "ad_mixed_ar1_tone: invalid arguments (M=%d, R=%p)\n",
                M, (void *)R);
        return;
    }
    if (!isfinite(rho) || fabs(rho) >= 1.0) {
        fprintf(stderr,
                "ad_mixed_ar1_tone: rho must be finite with |rho| < 1; "
                "got %g\n", rho);
        return;
    }
    if (freq_bin < 0 || freq_bin >= M) {
        fprintf(stderr,
                "ad_mixed_ar1_tone: freq_bin must be in [0, %d]; got %d\n",
                M - 1, freq_bin);
        return;
    }
    if (!isfinite(weight_tone) || weight_tone < 0.0 || weight_tone > 1.0) {
        fprintf(stderr,
                "ad_mixed_ar1_tone: weight_tone must be in [0, 1]; "
                "got %g\n", weight_tone);
        return;
    }

    double *R_ar = (double *)malloc((size_t)M * (size_t)M * sizeof(double));
    double *R_tone = (double *)malloc((size_t)M * (size_t)M * sizeof(double));
    if (!R_ar || !R_tone) {
        fprintf(stderr, "ad_mixed_ar1_tone: malloc failed for M=%d\n", M);
        if (R_ar) free(R_ar);
        if (R_tone) free(R_tone);
        return;
    }
    ad_circulant_ar1(M, rho, R_ar);

    fftw_complex *S = fftw_alloc_complex(M);
    fftw_complex *r = fftw_alloc_complex(M);
    if (!S || !r) {
        fprintf(stderr,
                "ad_mixed_ar1_tone: FFTW allocation failed for M=%d\n", M);
        free(R_ar); free(R_tone);
        if (S) fftw_free(S);
        if (r) fftw_free(r);
        return;
    }
    for (int k = 0; k < M; k++) { S[k][0] = 0.0; S[k][1] = 0.0; }
    S[freq_bin][0] = (double)M / 2.0;
    S[(M - freq_bin) % M][0] = (double)M / 2.0;
    fftw_plan plan = fftw_plan_dft_1d(M, S, r, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(plan);
    fftw_destroy_plan(plan);

    double *row_tone = (double *)malloc((size_t)M * sizeof(double));
    if (!row_tone) {
        fprintf(stderr, "ad_mixed_ar1_tone: malloc failed (row_tone)\n");
        free(R_ar); free(R_tone);
        fftw_free(S); fftw_free(r);
        return;
    }
    for (int k = 0; k < M; k++) row_tone[k] = r[k][0] / (double)M;
    fftw_free(S);
    fftw_free(r);

    double diag_tone = row_tone[0];
    if (diag_tone > 0.0) {
        for (int k = 0; k < M; k++) row_tone[k] /= diag_tone;
    } else {
        fprintf(stderr,
                "ad_mixed_ar1_tone: warning: tone diagonal is non-positive "
                "(%g); leaving tone covariance unnormalized\n", diag_tone);
    }
    circulant_from_row(M, row_tone, R_tone);
    free(row_tone);

    double w = weight_tone;
    for (int i = 0; i < M * M; i++) {
        R[i] = (1.0 - w) * R_ar[i] + w * R_tone[i];
    }
    free(R_ar);
    free(R_tone);
}
