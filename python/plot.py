#!/usr/bin/env python3
"""
plot.py
=======

Reads the canonical CSV files in ../data/results/ and produces the four
figures of the paper. Run after make_data.py (or rely on the shipped CSVs).

Usage:
    python plot.py                       # all four figures
    python plot.py --fig 1               # only Fig 1
    python plot.py --out-dir /tmp/figs   # write somewhere else
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "data")


def load_csv(path):
    """Load a CSV with header into a dict of column-name to list of strings."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = {h: [] for h in header}
        for row in reader:
            for h, v in zip(header, row):
                cols[h].append(v)
    return cols


def load_metadata(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------

def plot_fig1(data_root, out_dir):
    csv_path = os.path.join(data_root, "results", "fig1_mse_vs_L.csv")
    meta_path = os.path.join(data_root, "results", "fig1_metadata.json")
    cols = load_csv(csv_path)
    meta = load_metadata(meta_path)
    L = np.array([int(v) for v in cols["L"]])
    sample = np.array([float(v) for v in cols["excess_mse_sample"]])
    ad_only = np.array([float(v) for v in cols["excess_mse_ad"]])
    ad_temp = np.array([float(v) for v in cols["excess_mse_ad_temporal"]])

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.loglog(L, sample, "o-", linewidth=1.4, markersize=4.2,
              label="sample cov. Wiener")
    ax.loglog(L, ad_only, "s-", linewidth=1.4, markersize=4.2,
              label=r"AD-cyclic ($L{=}1$)")
    ax.loglog(L, ad_temp, "^-", linewidth=1.4, markersize=4.2,
              label="AD-cyclic + temporal")
    ax.loglog(L, sample[0] / L, ":", color="0.55", linewidth=0.9,
              label=r"$1/L$ ref")
    ax.loglog(L, ad_temp[0] / L, "--", color="0.55", linewidth=0.9,
              label=r"$1/(ML)$ ref")
    ax.set_xlabel("number of snapshots $L$", fontsize=8)
    ax.set_ylabel("excess Wiener MSE over oracle floor", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.6, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    out = os.path.join(out_dir, "fig1_mse_vs_L.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print(f"  wrote {out}")
    return meta


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------

def plot_fig2(data_root, out_dir):
    csv_path = os.path.join(data_root, "results", "fig2_mse_vs_SNR.csv")
    cols = load_csv(csv_path)
    snr = np.array([float(v) for v in cols["snr_db"]])
    diag = np.array([float(v) for v in cols["excess_mse_diag_loading"]])
    ad = np.array([float(v) for v in cols["excess_mse_ad"]])
    has_combined = "excess_mse_combined" in cols

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.semilogy(snr, diag, "o-", linewidth=1.4, markersize=4.2,
                label="diagonal loading")
    ax.semilogy(snr, ad, "s-", linewidth=1.4, markersize=4.2,
                label="AD-cyclic")
    if has_combined:
        combined = np.array([float(v) for v in cols["excess_mse_combined"]])
        ax.semilogy(snr, combined, "^--", linewidth=1.4, markersize=4.0,
                    label="combined (oracle $\\beta$)", color="#2ca02c")
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.set_ylabel("excess Wiener MSE over oracle floor", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.6, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    out = os.path.join(out_dir, "fig2_mse_vs_SNR.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------

def plot_fig3(data_root, out_dir):
    csv_path = os.path.join(data_root, "results", "fig3_signal_regimes.csv")
    cols = load_csv(csv_path)
    regimes = cols["regime"]
    snr = [float(v) for v in cols["snr_db"]]
    mse = [float(v) for v in cols["excess_mse_ad"]]
    by_regime = defaultdict(list)
    for r, s, m in zip(regimes, snr, mse):
        by_regime[r].append((s, m))

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    markers = ["o", "s", "^", "D", "v"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    label_map = {
        "AR1_rho0.50": "AR(1) rho=0.50",
        "AR1_rho0.70": "AR(1) rho=0.70",
        "AR1_rho0.90": "AR(1) rho=0.90",
        "AR1_rho0.95": "AR(1) rho=0.95",
        "mixed_AR1_tone": "AR(1)+tone",
    }
    order = ["AR1_rho0.50", "AR1_rho0.70", "AR1_rho0.90", "AR1_rho0.95",
             "mixed_AR1_tone"]
    for j, key in enumerate(order):
        if key not in by_regime:
            continue
        pts = sorted(by_regime[key])
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        ax.semilogy(x, y, marker=markers[j], color=colors[j],
                    linewidth=1.4, markersize=4.2,
                    label=label_map.get(key, key))
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.set_ylabel("excess Wiener MSE over oracle floor", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.6, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    out = os.path.join(out_dir, "fig3_signal_regimes.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Figure 4
# ---------------------------------------------------------------------------

def plot_fig4(data_root, out_dir):
    csv_path = os.path.join(data_root, "results", "fig4_colored_noise.csv")
    cols = load_csv(csv_path)
    noise = cols["noise_type"]
    snr = [float(v) for v in cols["snr_db"]]
    mse = [float(v) for v in cols["excess_mse_ad"]]
    by_noise = defaultdict(list)
    for n, s, m in zip(noise, snr, mse):
        by_noise[n].append((s, m))

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    markers = ["o", "s", "^", "D", "v"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    label_map = {
        "white":                 "white noise",
        "ar1_rho0.6":            "AR(1) noise (rho=0.6)",
        "pink":                  "pink (1/f) noise",
        "narrowband_interferer": "narrowband interferer",
        "heavy_tailed_95_5":     "heavy-tailed (95/5 mixture)",
    }
    order = ["white", "ar1_rho0.6", "pink",
             "narrowband_interferer", "heavy_tailed_95_5"]
    for j, key in enumerate(order):
        if key not in by_noise:
            continue
        pts = sorted(by_noise[key])
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        ax.semilogy(x, y, marker=markers[j], color=colors[j],
                    linewidth=1.4, markersize=4.2,
                    label=label_map.get(key, key))
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.set_ylabel("excess Wiener MSE over oracle floor", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.2, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    out = os.path.join(out_dir, "fig4_colored_noise.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default=DATA_ROOT_DEFAULT)
    p.add_argument("--out-dir", type=str, default="./figures_out")
    p.add_argument("--fig", type=int, choices=[1, 2, 3, 4])
    args = p.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"reading from: {os.path.abspath(args.data_root)}")
    print(f"writing to:   {out_dir}")

    if args.fig is None or args.fig == 1: plot_fig1(args.data_root, out_dir)
    if args.fig is None or args.fig == 2: plot_fig2(args.data_root, out_dir)
    if args.fig is None or args.fig == 3: plot_fig3(args.data_root, out_dir)
    if args.fig is None or args.fig == 4: plot_fig4(args.data_root, out_dir)


if __name__ == "__main__":
    main()
