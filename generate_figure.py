"""Generate publication-quality intervention comparison figure.

Reads results_{model}.json, produces a 3x2 grid:
  Left column: Behavioral Drop
  Right column: Activation Preservation Score (APS)
Output: 300+ DPI PNG for journal submission.
"""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="pythia-1.4b", help="Model name matching results file")
parser.add_argument("--out", default="intervention_comparison", help="Output filename stem")
args = parser.parse_args()
MODEL = args.model

# ── Settings ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Colorblind-friendly palette (Wong, 2011)
COLORS = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
]
METHODS = ["zero_ablation", "mean_ablation", "resample_ablation",
           "gaussian_noise", "activation_patching", "activation_steering"]
LABELS = {
    "zero_ablation": "Zero ablation",
    "mean_ablation": "Mean ablation",
    "resample_ablation": "Resample ablation",
    "gaussian_noise": "Gaussian noise",
    "activation_patching": "Activation patching",
    "activation_steering": "Activation steering",
}
CIRCUITS = ["ioi", "greater_than", "docstring"]
CIRCUIT_TITLES = {
    "ioi": "IOI",
    "greater_than": "Greater-Than",
    "docstring": "Docstring",
}

# ── Load data ─────────────────────────────────────────────────────
results_dir = Path(__file__).parent / "results"
data_path = results_dir / f"results_{MODEL}.json"
assert data_path.exists(), f"Data file not found: {data_path}"
with open(data_path) as f:
    data = json.load(f)
print(f"Loaded: {data_path.name}")

# ── Plot ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.5))

for row, ckt in enumerate(CIRCUITS):
    layers = sorted(data[ckt].keys(), key=int)
    layer_ids = [int(l) for l in layers]

    # Left: Behavioral Drop
    ax_bd = axes[row, 0]
    for i, method in enumerate(METHODS):
        bd_vals = [data[ckt][l][method]["behavioral_drop"] for l in layers]
        ax_bd.plot(layer_ids, bd_vals, color=COLORS[i], linewidth=1.2,
                   marker="o", markersize=2.5, markevery=4, label=LABELS[method])
    ax_bd.set_title(f"{CIRCUIT_TITLES[ckt]}: Behavioral Drop")
    ax_bd.set_xlabel("Layer")
    ax_bd.set_ylabel("Drop")
    ax_bd.set_ylim(-0.05, 1.08)
    ax_bd.set_xlim(-0.5, max(layer_ids) + 0.5)
    ax_bd.grid(True, alpha=0.25, linewidth=0.5)

    # Right: Activation Preservation Score (APS)
    ax_aps = axes[row, 1]
    for i, method in enumerate(METHODS):
        aps_vals = [data[ckt][l][method]["aps"] for l in layers]
        ax_aps.plot(layer_ids, aps_vals, color=COLORS[i], linewidth=1.2,
                    marker="o", markersize=2.5, markevery=4, label=LABELS[method])
    ax_aps.set_title(f"{CIRCUIT_TITLES[ckt]}: Activation Preservation Score (APS)")
    ax_aps.set_xlabel("Layer")
    ax_aps.set_ylabel("APS")
    ax_aps.set_ylim(-0.05, 1.08)
    ax_aps.set_xlim(-0.5, max(layer_ids) + 0.5)
    ax_aps.grid(True, alpha=0.25, linewidth=0.5)

# Shared legend at bottom
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3,
           frameon=True, fancybox=False, edgecolor="gray",
           fontsize=7.5, bbox_to_anchor=(0.5, -0.01))

fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.subplots_adjust(hspace=0.35, wspace=0.30)

# ── Save ──────────────────────────────────────────────────────────
stem = args.out
out_png = results_dir / f"{stem}.png"
out_pdf = results_dir / f"{stem}.pdf"
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
plt.close(fig)
