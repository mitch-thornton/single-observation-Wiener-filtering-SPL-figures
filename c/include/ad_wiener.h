/*
 * ad_wiener.h
 *
 * C reference implementation of the Algebraic-Diversity (AD) cyclic
 * group-averaged covariance estimator and the Wiener filter built from it.
 *
 * Companion to:
 *   M. A. Thornton, "Single-Observation Wiener Filtering via Group-Averaged
 *   Covariance Estimation," IEEE Signal Processing Letters, 2026.
 *
 * Storage convention: all matrices are M x M, double precision, stored in
 * row-major order in a single contiguous buffer of length M*M. All vectors
 * are length M, double precision, stored contiguously.
 *
 * Input validation: each function checks its arguments and prints a
 * diagnostic to stderr for invalid inputs (non-positive M, NULL pointers,
 * out-of-range parameters such as |rho| >= 1 or alpha < 0). Functions
 * return without writing to their output buffers in those cases. Functions
 * returning a double return NaN on input error. Functions that take
 * pathological-but-valid inputs (rho very close to 1, lambda=0 with
 * Lcols < M) print a warning to stderr and proceed.
 *
 * Dependencies: FFTW3 for the cyclic-autocorrelation FFT, LAPACKE for the
 * Cholesky factorization and the positive-definite linear solve. Both
 * libraries are widely available on Linux and macOS via the system package
 * manager.
 *
 * License: MIT (see ../LICENSE).
 * Patent notice: see ../PATENTS.md.
 */

#ifndef AD_WIENER_H
#define AD_WIENER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Signal covariance generators                                              */
/* ------------------------------------------------------------------------- */

/* Fill R (M x M, row-major) with the circular AR(1) covariance for
 * correlation parameter rho. Diagonal is 1.0. */
void ad_circulant_ar1(int M, double rho, double *R);

/* Fill R (M x M, row-major) with a circulant pink-noise (1/f^alpha)
 * covariance on the cyclic frequency grid. eps is a small regularizer to
 * avoid division by zero at f=0. Diagonal is normalized to 1.0. */
void ad_circulant_pink(int M, double alpha, double eps, double *R);

/* Fill R with a circulant covariance for a mixed signal:
 *   (1 - weight_tone) * AR(1)(rho) + weight_tone * tone(freq_bin).
 * Both components are circulant; sum is circulant. Diagonal is 1.0. */
void ad_mixed_ar1_tone(int M, double rho, int freq_bin, double weight_tone,
                       double *R);

/* ------------------------------------------------------------------------- */
/* Sample generation                                                         */
/* ------------------------------------------------------------------------- */

/* Compute the lower-triangular Cholesky factor L of R (M x M, row-major)
 * such that R = L L^T. L is written in-place into Lout (M x M, row-major,
 * lower triangular; upper triangle set to zero). A small ridge of 1e-12 is
 * added to the diagonal for numerical safety. Returns 0 on success. */
int ad_cholesky(int M, const double *R, double *Lout);

/* Apply Lout (lower-triangular Cholesky factor) to z to produce x = L z.
 * z and x are length-M vectors. */
void ad_apply_cholesky(int M, const double *L, const double *z, double *x);

/* ------------------------------------------------------------------------- */
/* Covariance estimators                                                     */
/* ------------------------------------------------------------------------- */

/* Conventional sample covariance from L snapshots stacked as columns of X
 * (M rows, L columns, column-major within each snapshot but full matrix
 * stored row-major, with X[i*Lcols + l] being the i-th component of the
 * l-th snapshot). Result Rhat is M x M, row-major. */
void ad_sample_covariance(int M, int Lcols, const double *X, double *Rhat);

/* Cyclic group-averaged covariance estimator from L snapshots. For each
 * snapshot, compute the cyclic autocorrelation via FFT and form a circulant
 * matrix; average over snapshots. Output is full-rank M x M, row-major. */
void ad_cyclic_group_averaged_covariance(int M, int Lcols, const double *X,
                                          double *Rhat);

/* Sample covariance plus diagonal loading lambda * I. */
void ad_diagonal_loaded_covariance(int M, int Lcols, const double *X,
                                    double lambda, double *Rhat);

/* Oracle diagonal-loading parameter:
 *   lambda* = (trace(R_signal) + sigma_n^2 * M) / M^2. */
double ad_optimal_diagonal_loading_lambda(int M, const double *R_signal,
                                           double sigma_n2);

/* ------------------------------------------------------------------------- */
/* Closed-form Wiener MSE                                                    */
/* ------------------------------------------------------------------------- */

/* Closed-form Wiener MSE evaluated against R_signal and R_noise. If R_noise
 * is NULL, R_noise = sigma_n2 * I. The filter is built from R_hat using a
 * white-noise denominator at sigma_n2_assumed = trace(R_noise) / M. */
double ad_wiener_filter_mse(int M, const double *R_signal, double sigma_n2,
                             const double *R_hat, const double *R_noise);

/* Closed-form oracle Wiener MSE with full knowledge of R_signal and R_noise.
 * If R_noise is NULL, R_noise = sigma_n2 * I. */
double ad_oracle_wiener_mse(int M, const double *R_signal, double sigma_n2,
                             const double *R_noise);

/* ------------------------------------------------------------------------- */
/* CSV input/output                                                          */
/* ------------------------------------------------------------------------- */

/* Load a 2D matrix of doubles from a CSV file with an optional header row.
 * If has_header is non-zero, the first line is skipped. Returns the data as
 * a newly malloc'd row-major buffer of size n_rows * n_cols. The caller is
 * responsible for free'ing both *out_data and the returned arrays. Returns
 * 0 on success, nonzero on error. */
int ad_read_csv(const char *path, int has_header,
                int *n_rows, int *n_cols, double **out_data);

/* Write a 2D matrix of doubles to a CSV file. Each row contains n_cols
 * comma-separated values formatted as %.12e. If header is non-NULL, it is
 * written as the first line (caller responsible for proper formatting).
 * Returns 0 on success, nonzero on error. */
int ad_write_csv(const char *path, const char *header,
                 int n_rows, int n_cols, const double *data);

#ifdef __cplusplus
}
#endif

#endif /* AD_WIENER_H */
