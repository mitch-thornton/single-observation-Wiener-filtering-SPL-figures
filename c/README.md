# C Reference Implementation

Faithful C port of the Python reference, using FFTW for the
cyclic-autocorrelation FFT and LAPACKE for the Cholesky factorization
and positive-definite linear solve. All matrices are double precision,
row-major.

## File layout

```
c/
├── Makefile
├── include/
│   └── ad_wiener.h                  Public C API (one header)
├── src/
│   ├── covariance.c                 Signal covariance generators
│   ├── group_avg.c                  AD-cyclic estimator + sample covariance
│   ├── baseline_regularization.c    Diagonal loading (separate file so
│   │                                readers can swap in alternative
│   │                                regularizers)
│   ├── wiener.c                     Closed-form Wiener MSE
│   ├── csv_io.c                     CSV reader and writer
│   └── main.c                       CLI entry point
└── tests/
    └── test_smoke.c                 Corner-case smoke test
```

## Build prerequisites

  - A C99 compiler (`cc`, `gcc`, or `clang`)
  - FFTW3 development headers and library
  - LAPACKE development headers and library
  - GNU `make`
  - `pkg-config` (optional but recommended for automatic flag detection)

### Ubuntu/Debian

```bash
sudo apt install build-essential libfftw3-dev liblapacke-dev pkg-config
```

### macOS (Homebrew)

```bash
brew install fftw lapack
```

### Manual flags (if pkg-config does not find the libraries)

```bash
make CFLAGS_EXTRA="-I/path/to/include" \
     LDFLAGS_EXTRA="-L/path/to/lib -lfftw3 -llapacke -llapack -lblas"
```

## Build

```bash
make            # produces ./ad_wiener
```

## Run the cross-language consistency test

```bash
make test
# or:
./ad_wiener test
```

Expected output (numbers may differ slightly across platforms):

```
Cross-language consistency test
  trials:           100
  max |C - Python|: 8.788e-13
  tolerance:        1.000e-10
  result:           PASS
```

The test reads `../data/samples/reference_samples.csv` (100 i.i.d.
standard-normal draws of dimension 16), applies the canonical Cholesky
factor of R_signal (M=16, rho=0.9), runs the AD-cyclic estimator on each
trial, and computes the Wiener MSE. It compares each per-trial MSE to the
value the Python reference produced (shipped in
`../data/samples/reference_results.csv`). Agreement to better than 1e-10
is required to PASS.

## Run the corner-case smoke test

```bash
make test_smoke
# or:
./tests/test_smoke
```

Exercises the small-M case (M=2), large-M case (M=128), boundary
parameters (rho=0, alpha=0, weight_tone=0/1, freq_bin at edges), extreme
SNR values, the diagonal-loaded baseline at rank-deficient settings, and
the Cholesky factorization. Prints PASS/FAIL per test and exits nonzero
if any test fails. The test deliberately exercises the input-validation
paths, so several stderr messages from validation are expected during
the run.

## Run the Fig. 2 reproduction demo

```bash
make fig2
```

Applies the AD-cyclic estimator to the reference sample set at six SNR
values (-5, 0, 5, 10, 15, 20 dB) and writes the results to
`fig2_c_output.csv`. The MSE values will not match the canonical
`fig2_mse_vs_SNR.csv` numerically because the canonical run uses 1000
trials drawn from NumPy's PRNG while the C demo uses the 100 trials in
`reference_samples.csv`; both, however, follow the same trend.

## API summary

```c
#include "ad_wiener.h"

/* Signal covariance generators */
void ad_circulant_ar1(int M, double rho, double *R);
void ad_circulant_pink(int M, double alpha, double eps, double *R);
void ad_mixed_ar1_tone(int M, double rho, int freq_bin,
                       double weight_tone, double *R);

/* Sampling helpers (Cholesky-based) */
int  ad_cholesky(int M, const double *R, double *Lout);
void ad_apply_cholesky(int M, const double *L, const double *z, double *x);

/* AD core estimators (in group_avg.c) */
void ad_sample_covariance(int M, int Lcols, const double *X, double *Rhat);
void ad_cyclic_group_averaged_covariance(int M, int Lcols,
                                          const double *X, double *Rhat);

/* Baseline regularization (in baseline_regularization.c) */
void ad_diagonal_loaded_covariance(int M, int Lcols, const double *X,
                                    double lambda, double *Rhat);
double ad_optimal_diagonal_loading_lambda(int M, const double *R_signal,
                                           double sigma_n2);

/* Closed-form Wiener MSE */
double ad_wiener_filter_mse(int M, const double *R_signal, double sigma_n2,
                             const double *R_hat, const double *R_noise);
double ad_oracle_wiener_mse(int M, const double *R_signal, double sigma_n2,
                             const double *R_noise);

/* CSV I/O */
int ad_read_csv(const char *path, int has_header,
                int *n_rows, int *n_cols, double **out_data);
int ad_write_csv(const char *path, const char *header,
                 int n_rows, int n_cols, const double *data);
```

## Implementation notes

  - All matrices are row-major: `R[i * M + j]` is row i, column j.
  - Multi-snapshot data X is stored M rows by L columns:
    `X[i * Lcols + l]` is the i-th component of the l-th snapshot.
  - The cyclic group average is computed via FFT in O(M log M) per
    snapshot. For each snapshot x_l:
    `r_l = (1/M) * IFFT(|FFT(x_l)|^2)`, then form the circulant matrix
    with first row r_l and average over snapshots.
  - The Wiener filter solve uses LAPACKE_dposv (positive-definite via
    Cholesky, in-place). When the Cholesky breaks down (which should not
    happen for the matched-group case but might for pathological inputs),
    the function returns NaN.
  - Input validation prints to `stderr` for invalid arguments (negative
    M, non-finite rho, freq_bin out of range, etc.) and returns without
    writing into the output buffer; pathological-but-valid inputs (rho
    very close to 1, lambda=0 with L<M) print a warning and proceed.
  - There is no PRNG in the C code. Random samples must be supplied via
    CSV. This avoids cross-language seed mismatches and makes the C and
    Python implementations bit-identical on the same input samples.

## Adding a new regularization comparator

`baseline_regularization.c` is intentionally separate from the AD core so
that you can swap in an alternative regularizer without disturbing the
AD-cyclic implementation. Implement a function with the signature

```c
void my_regularizer(int M, int Lcols, const double *X,
                    /* extra parameters */, double *Rhat);
```

following the pattern of `ad_diagonal_loaded_covariance`. Add it to the
Makefile's `SRC` list, declare it in `ad_wiener.h` (or a separate header
that you provide), and call it in your own driver. The Wiener-MSE
evaluation downstream is unchanged.

## Clean

```bash
make clean
```

Removes object files, both executables, and any `fig2_c_output.csv` from
previous runs.
