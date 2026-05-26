/*
 * group_avg.c
 *
 * The AD-cyclic group-averaged covariance estimator (computed via FFT in
 * O(M log M) per snapshot) plus the conventional sample covariance.
 *
 * Diagonal loading and other baseline regularization methods live in
 * baseline_regularization.c; this file is dedicated to the AD core and
 * the conventional baseline used by Fig. 1.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fftw3.h>

#include "ad_wiener.h"

/* X is stored row-major as M rows by Lcols columns. X[i * Lcols + l] gives
 * the i-th component of the l-th snapshot. */

void ad_sample_covariance(int M, int Lcols, const double *X, double *Rhat) {
    if (M <= 0 || Lcols <= 0 || X == NULL || Rhat == NULL) {
        fprintf(stderr,
                "ad_sample_covariance: invalid arguments "
                "(M=%d, Lcols=%d, X=%p, Rhat=%p)\n",
                M, Lcols, (const void *)X, (void *)Rhat);
        return;
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            double s = 0.0;
            for (int l = 0; l < Lcols; l++) {
                s += X[i * Lcols + l] * X[j * Lcols + l];
            }
            Rhat[i * M + j] = s / (double)Lcols;
        }
    }
}

void ad_cyclic_group_averaged_covariance(int M, int Lcols, const double *X,
                                          double *Rhat) {
    if (M <= 0 || Lcols <= 0 || X == NULL || Rhat == NULL) {
        fprintf(stderr,
                "ad_cyclic_group_averaged_covariance: invalid arguments "
                "(M=%d, Lcols=%d, X=%p, Rhat=%p)\n",
                M, Lcols, (const void *)X, (void *)Rhat);
        return;
    }

    /* For each snapshot x_l: compute cyclic autocorrelation r_l via FFT,
     * form circulant matrix from r_l, accumulate. Average over Lcols. */
    fftw_complex *xf = fftw_alloc_complex(M);
    fftw_complex *xf_in = fftw_alloc_complex(M);
    fftw_complex *r_complex = fftw_alloc_complex(M);
    fftw_complex *psd = fftw_alloc_complex(M);
    if (!xf || !xf_in || !r_complex || !psd) {
        fprintf(stderr,
                "ad_cyclic_group_averaged_covariance: FFTW allocation failed "
                "for M=%d\n", M);
        if (xf) fftw_free(xf);
        if (xf_in) fftw_free(xf_in);
        if (r_complex) fftw_free(r_complex);
        if (psd) fftw_free(psd);
        return;
    }

    fftw_plan fwd = fftw_plan_dft_1d(M, xf_in, xf, FFTW_FORWARD,
                                      FFTW_ESTIMATE);
    fftw_plan bwd = fftw_plan_dft_1d(M, psd, r_complex, FFTW_BACKWARD,
                                      FFTW_ESTIMATE);

    memset(Rhat, 0, (size_t)M * (size_t)M * sizeof(double));
    double *row = (double *)malloc((size_t)M * sizeof(double));
    if (!row) {
        fprintf(stderr,
                "ad_cyclic_group_averaged_covariance: malloc failed for row "
                "buffer of length %d\n", M);
        fftw_destroy_plan(fwd);
        fftw_destroy_plan(bwd);
        fftw_free(xf); fftw_free(xf_in);
        fftw_free(r_complex); fftw_free(psd);
        return;
    }

    for (int l = 0; l < Lcols; l++) {
        for (int i = 0; i < M; i++) {
            xf_in[i][0] = X[i * Lcols + l];
            xf_in[i][1] = 0.0;
        }
        fftw_execute(fwd);

        /* PSD = |X(f)|^2. */
        for (int k = 0; k < M; k++) {
            double re = xf[k][0];
            double im = xf[k][1];
            psd[k][0] = re * re + im * im;
            psd[k][1] = 0.0;
        }
        fftw_execute(bwd);

        /* FFTW IFFT does not divide by M, so r_complex / M^2 is the
         * cyclic autocorrelation row scaled by 1/M (the AD definition). */
        for (int k = 0; k < M; k++) {
            row[k] = r_complex[k][0] / ((double)M * (double)M);
        }
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < M; j++) {
                int kk = (j - i + M) % M;
                Rhat[i * M + j] += row[kk];
            }
        }
    }

    for (int i = 0; i < M * M; i++) Rhat[i] /= (double)Lcols;

    free(row);
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(bwd);
    fftw_free(xf);
    fftw_free(xf_in);
    fftw_free(r_complex);
    fftw_free(psd);
}
