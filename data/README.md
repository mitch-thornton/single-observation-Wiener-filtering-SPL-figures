# Data Files

This directory contains the canonical CSV data sets that reproduce
Figures 1 through 4 of the paper, plus a small reference sample set
used for cross-language consistency testing.

## File format

All CSV files use a single comma-separated header line followed by data
rows. Numeric values are written with 12 significant digits in scientific
notation, sufficient for double-precision round-trip accuracy to within
about 1e-13. Integer columns (such as L) are written without exponents.
String columns (such as regime in Fig. 3 and noise_type in Fig. 4) are
written as plain text.

## results/

Per-figure canonical data. Each file pairs a figN_*.csv data file with a
figN_metadata.json parameter file.

### fig1_mse_vs_L.csv

Excess Wiener MSE versus number of snapshots L for three estimators on a
circular AR(1) signal with M=16, rho=0.9, SNR=10 dB.

Columns: L, excess_mse_sample, excess_mse_ad, excess_mse_ad_temporal.

### fig2_mse_vs_SNR.csv

Excess Wiener MSE at L=1 versus SNR for three estimators on the same
circular AR(1) signal at rho=0.9. The combined estimator is a convex
combination of the diagonal-loaded sample and AD-cyclic estimators with
oracle beta tuned per SNR.

Columns:
  - snr_db: SNR in dB
  - excess_mse_diag_loading: diagonal loading at oracle lambda
  - excess_mse_ad: AD-cyclic group-averaged covariance
  - excess_mse_combined: (1 - beta) R_DL + beta R_AD with oracle beta
  - beta_star: oracle beta value at this SNR (in [0, 1]; 0 = pure
    diagonal loading, 1 = pure AD-cyclic)

### fig3_signal_regimes.csv

Excess Wiener MSE at L=1 versus SNR for AD-cyclic across five circulant
signal regimes: AR(1) at rho in {0.5, 0.7, 0.9, 0.95} plus mixed
AR(1)+circulant-tone at rho=0.7.

Columns: regime, rho, snr_db, excess_mse_ad. The regime column is a
string label.

### fig4_colored_noise.csv

Excess Wiener MSE at L=1 versus SNR for AD-cyclic on a circular AR(1)
signal at rho=0.9 in five noise environments:

  - white: white Gaussian noise (baseline)
  - ar1_rho0.6: AR(1) noise at rho_n = 0.6
  - pink: pink (1/f) noise
  - narrowband_interferer: circulant covariance with 70% of power at
    DFT bin k=2, plus a white-noise floor for invertibility
  - heavy_tailed_95_5: i.i.d. Tukey 95/5 contaminated normal at variance
    ratio 25; same effective covariance as white noise but heavier tails

Columns: noise_type, snr_db, excess_mse_ad.

## samples/

Cross-language consistency test set. See the metadata.json in this
directory for parameters.

### reference_samples.csv

100 rows; each row has columns trial, z_0, ..., z_15 containing 16
i.i.d. standard-normal draws.

### reference_results.csv

100 rows; each row has columns trial, wiener_mse_ad_cyclic containing
the per-trial excess Wiener MSE that the Python reference implementation
produces for the corresponding sample row.

### reference_metadata.json

Documents the signal model used to derive reference_results.csv from
reference_samples.csv: M=16, rho=0.9, SNR=10 dB, oracle floor, and the
seed used to draw the standard-normal samples.

## Regenerating the data

To regenerate everything from scratch with the canonical seed:

```bash
cd ../python
python make_data.py
```

To regenerate just one figure or with custom parameters:

```bash
python make_data.py --fig 2 --seed 31
python make_data.py --quick     # 50 trials, fast iteration
python make_data.py --precision longdouble
```

Default seed is 20260427 (prime, paper submission date), documented in
each figure's metadata.json. Different seeds produce statistically
equivalent but numerically distinct runs.
