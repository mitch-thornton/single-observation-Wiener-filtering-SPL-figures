# SPL Paper Companion: Single-Observation Wiener Filtering

Companion repository for:

> M. A. Thornton, "Single-Observation Wiener Filtering via Group-Averaged
> Covariance Estimation," IEEE Signal Processing Letters, 2026.

This repository contains:

  - **Reference implementations** of the cyclic group-averaged covariance
    estimator (AD-cyclic) and the Wiener filter built from it, in both
    Python and C, with a clearly separated baseline-regularization module
    (diagonal loading) so readers can plug in alternative comparators.
  - **Canonical CSV data files** that reproduce Figures 1 through 4 of
    paper revision 6.3 exactly, including the combined estimator in
    Fig. 2 and the five-environment Fig. 4.
  - **A small reference sample set** for cross-language consistency
    testing between the Python and C implementations.
  - **Plotting and generation scripts** so readers can either reproduce
    the paper's figures from the shipped data or generate new data with
    their own parameters.
  - **Corner-case smoke tests** for both languages.

GitHub: <set this to your repo URL after upload>

## Quick start

```bash
# Reproduce the paper's figures from the shipped CSV data.
cd python
pip install -r requirements.txt
python reproduce.py

# Generate new data with custom parameters.
python generate.py --seed 31 --trials 2000

# Use extended precision for the matrix algebra.
python generate.py --precision longdouble

# Run the corner-case smoke test (Python).
python tests/test_corner_cases.py

# Run the cross-language consistency test (Python).
python tests/test_consistency.py

# Build and test the C implementation.
cd ../c
make            # requires libfftw3-dev and liblapacke-dev
make test       # cross-language consistency check, expect PASS
make test_smoke # corner-case smoke test, expect PASS
make fig2       # demo: SNR sweep using the canonical sample set
```

## Repository layout

```
spl_companion/
├── README.md                    This file
├── LICENSE                      MIT
├── PATENTS.md                   Patent notice
├── data/
│   ├── README.md
│   ├── results/
│   │   ├── fig{1,2,3,4}_*.csv         Canonical data, Figs. 1-4
│   │   └── fig{1,2,3,4}_metadata.json
│   └── samples/
│       ├── reference_samples.csv
│       ├── reference_results.csv
│       └── reference_metadata.json
├── python/
│   ├── ad_wiener.py             AD-cyclic estimator + signal/noise
│   │                            covariances + Wiener MSE
│   ├── baseline_regularization.py
│   │                            Diagonal loading (baseline comparator)
│   ├── make_data.py             Generates the canonical CSVs
│   ├── generate.py              CLI wrapper around make_data.py
│   ├── plot.py                  Reads CSVs, produces PDF/PNG figures
│   ├── reproduce.py             Convenience wrapper around plot.py
│   ├── tests/
│   │   ├── test_consistency.py
│   │   └── test_corner_cases.py
│   └── requirements.txt
└── c/
    ├── README.md
    ├── Makefile
    ├── include/
    │   └── ad_wiener.h
    ├── src/
    │   ├── covariance.c
    │   ├── group_avg.c
    │   ├── baseline_regularization.c
    │   ├── wiener.c
    │   ├── csv_io.c
    │   └── main.c
    └── tests/
        └── test_smoke.c
```

## What's new in v3 versus v2

Tracks paper revision 6.3:

  - **Fig. 2 has three curves now.** New `excess_mse_combined` and
    `beta_star` columns in `fig2_mse_vs_SNR.csv`. The combined estimator
    is the convex combination
    `(1 - beta) * R_DL(x; lambda) + beta * R_AD(x)` with oracle beta
    tuned per SNR. Sits at or below both component curves at every SNR.
  - **Fig. 4 has five curves now.** Two new noise types added to
    `fig4_colored_noise.csv`:
      * `narrowband_interferer`: circulant covariance with 70% power at
        DFT bin k=2 plus a white floor for invertibility
      * `heavy_tailed_95_5`: i.i.d. Tukey 95/5 contaminated normal at
        variance ratio 25
  - **Two new helpers** in `python/ad_wiener.py`:
      * `circulant_narrowband_interferer(M, freq_bin, frac_interferer)`
      * `sample_heavy_tailed_iid(noise_power, M, n_trials, rng, ...)`
  - **Plotting** updated to render the new curves and labels.

## What "the data" is

Two complementary data sets:

**1. Canonical results** (`data/results/`): the per-figure CSV outputs
produced by `python/make_data.py` with seed 20260427. These are the exact
values plotted in Figures 1 through 4 of paper revision 6.3. A reader
who only wants to verify the plots needs nothing more.

**2. Reference samples** (`data/samples/`): 100 standard-normal draws
of dimension 16, plus the Wiener-MSE values that the Python reference
produces from them. Used by the cross-language consistency test; both
Python and C produce the same MSE values from the same input samples to
within numerical precision (about 1e-12).

## How the Python and C implementations relate

Python is the canonical reference. C is a faithful port using FFTW for
the cyclic-autocorrelation FFT and LAPACKE for the Cholesky and
positive-definite linear solve. Both implementations, given the same
input samples, produce Wiener MSE values that agree to about 1e-12
absolute (run `make test` in the c/ directory).

The Python implementation can run the full simulation from scratch using
NumPy's PRNG. The C implementation does not include a PRNG; instead it
reads pre-drawn samples from CSV. This avoids any cross-language seed
mismatch. The C implementation does not currently include the combined
estimator from Fig. 2 in v3 (it remains a Python-only construction in
the companion repo); adding it to C is straightforward via a 1D oracle
beta sweep, which I am happy to add if requested.

## Floating-point precision

Default is double (`np.float64` in Python; `double` in C). Python also
offers `--precision longdouble` for users who want to test sensitivity.
On Linux x86_64 this is 80-bit extended precision; elsewhere it falls
back to float64 with a printed note. See top-level documentation for
caveats (numpy.linalg.cholesky and scipy.linalg.solve do not support
longdouble end-to-end).

## Adding a new regularization comparator

Follow the pattern in `baseline_regularization.py`:

```python
def my_regularizer(X, **params):
    """X is M-by-L. Return an M-by-M positive-definite covariance estimate."""
    M, L = X.shape
    # ... compute Rhat ...
    return Rhat
```

Then in your own driver, call your function in place of
`baseline.diagonal_loaded_covariance` in `make_fig2`. The Wiener-MSE
evaluation downstream is unchanged.

## Reproducibility checklist

  - [x] Canonical seed: 20260427
  - [x] All shipped CSVs reproducible with `python make_data.py`
  - [x] Python and C agree to about 1e-12 on the reference sample set
  - [x] Plot reproduction reads only CSV, writes only PDF/PNG
  - [x] Generation parameterized by seed, trials, fig, precision
  - [x] Parameter validation in both languages
  - [x] Corner-case smoke tests in both languages

## License

Code: MIT (see LICENSE).
Algorithm: patent-protected; commercial use requires a separate license
(see PATENTS.md).

## Citation

If you use this code or the data files in academic work, please cite:

```bibtex
@article{thornton2026wiener,
  author  = {Thornton, Mitchell A.},
  title   = {Single-Observation {W}iener Filtering via Group-Averaged
             Covariance Estimation},
  journal = {IEEE Signal Processing Letters},
  year    = {2026}
}
```

## Contact

Mitchell A. Thornton, Darwin Deason Institute for Cybersecurity and
Department of Electrical and Computer Engineering, Southern Methodist
University. Email: mitch@smu.edu.
