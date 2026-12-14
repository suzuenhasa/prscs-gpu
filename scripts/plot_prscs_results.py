#!/usr/bin/env python3
"""Render publication-grade 3-panel dark-mode benchmark + 1000G validation figure for prscs-gpu."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/suzunik/prscs-gpu")

BG = "#0D1117"; PANEL = "#161B22"; GRID = "#262C36"; TEXT = "#E6EDF3"; MUTED = "#8B949E"
CYAN = "#00E5FF"; TEAL = "#38BDF8"; GREEN = "#3FB950"; AMBER = "#F59E0B"; PURPLE = "#A78BFA"; SLATE = "#64748B"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "text.color": TEXT, "font.family": "DejaVu Sans", "font.size": 10,
})

fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]})
fig.patch.set_facecolor(BG)

# PANEL A: Genome-Wide 1,703 LD Blocks x 1,000 Gibbs Iters Runtime
ax = axes[0]
labels = ["prscs-gpu\n(SMEM Cholesky)", "prscs-gpu\n(GPU + PCIe)", "C++ -O3\n(8 CPU Threads)", "C++ -O3\n(1 CPU Thread)"]
times = [12.07, 12.11, 150.1, 476.1]
cols = [CYAN, TEAL, AMBER, SLATE]
bars = ax.bar(np.arange(4), times, color=cols, width=0.58, zorder=3)
ax.set_yscale("log")
ax.set_ylim(5, 1400)
for i, (b, t) in enumerate(zip(bars, times)):
    txt = f"{t:.2f} s" if t < 30 else f"{t:.1f} s\n({t/60:.1f} min)"
    ax.text(b.get_x() + b.get_width()/2, t * 1.18, txt, ha="center", va="bottom",
            fontsize=9.1, fontweight="bold", color=cols[i] if i < 2 else TEXT)

ax.annotate("12.4× faster vs 8T C++\n39.5× faster vs 1T C++\n141,110 Cholesky-Gibbs/s",
            xy=(0, 17), xytext=(-0.35, 340),
            fontsize=8.6, fontweight="bold", color=GREEN,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0B2E1B", edgecolor=GREEN, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4, connectionstyle="arc3,rad=-0.15"))

ax.set_title("A. Genome-Wide PRS-CS-auto (1,703 LD Blocks × 1,000 Iters)", fontsize=11.2, fontweight="bold", pad=12)
ax.set_ylabel("Wall Time in Seconds (Log Scale — Lower is Better)", fontsize=10, fontweight="bold")
ax.set_xticks(np.arange(4))
ax.set_xticklabels(labels, fontsize=8.8)
ax.grid(axis="y", which="both", color=GRID, linestyle="--", linewidth=0.6, zorder=0)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# PANEL B: Real 1000 Genomes Phase 3 chr22 Held-Out Prediction R^2
ax = axes[1]
methods = ["Marginal\nGWAS", "Thresholded\nP+T", "PRS-CS-auto\n(prscs-gpu)", "PRS-CS-auto\n(CPU Ref.)", "Oracle\n(True β)"]
r2s = [0.3691, 0.3713, 0.5435, 0.5437, 0.5528]
c2 = [SLATE, AMBER, CYAN, PURPLE, GREEN]
bars2 = ax.bar(np.arange(5), r2s, color=c2, width=0.58, zorder=3)
for b, v, c in zip(bars2, r2s, c2):
    ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.4f}", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=c if c != SLATE else TEXT)
ax.annotate("+47% R² vs GWAS\n(98.3% of Oracle!)", xy=(2, 0.545), xytext=(0.15, 0.59),
            fontsize=8.6, fontweight="bold", color=GREEN,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0B2E1B", edgecolor=GREEN, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))
ax.set_ylim(0, 0.67)
ax.set_title("B. Real 1000G chr22 Held-Out Prediction (N=500, h²=0.50)", fontsize=11.2, fontweight="bold", pad=12)
ax.set_ylabel("Out-of-Sample Phenotype R²", fontsize=10, fontweight="bold")
ax.set_xticks(np.arange(5))
ax.set_xticklabels(methods, fontsize=8.6)
ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, zorder=0)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# PANEL C: Architecture Comparison (Global L_ws vs 100% SMEM Packed Cholesky + GPU/CPU Parity)
ax = axes[2]
stages = ["Global Workspace\nCholesky (v1)", "100% SMEM Packed\nCholesky (v2)", "8-Core CPU\nC++ -O3"]
k_rates = [82.88, 141.11, 11.35] # k Cholesky-Gibbs updates/s
c3 = [TEAL, CYAN, AMBER]
bars3 = ax.bar(np.arange(3), k_rates, color=c3, width=0.52, zorder=3)
for b, v, c in zip(bars3, k_rates, c3):
    ax.text(b.get_x() + b.get_width()/2, v + 3.0, f"{v:.1f}k/s", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color=c)
ax.text(1, 108, "GPU vs CPU Posterior\nr = 0.99991\nφ = 4.08e-3 vs 4.02e-3", ha="center", va="center",
        fontsize=8.8, fontweight="bold", color=TEXT,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=CYAN, lw=1.0))
ax.set_ylim(0, 170)
ax.set_title("C. Batched 128×128 Cholesky-Gibbs Throughput", fontsize=11.2, fontweight="bold", pad=12)
ax.set_ylabel("Thousands of Cholesky-Gibbs Block Steps / sec", fontsize=9.8, fontweight="bold")
ax.set_xticks(np.arange(3))
ax.set_xticklabels(stages, fontsize=9)
ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, zorder=0)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

fig.suptitle(
    "prscs-gpu: Zero-Dependency CUDA Bayesian Continuous-Shrinkage Polygenic Risk Score (PRS-CS-auto)\n"
    "1.70 Million 128×128 Cholesky-Gibbs Updates in 12.1 s on RTX 2070  •  Real 1000G chr22 R² = 0.5435 (r = 0.99991 vs CPU)",
    fontsize=13.0, fontweight="bold", y=0.99, color=TEXT
)
plt.tight_layout(rect=[0, 0, 1, 0.91])
out_png = ROOT / "results/prscs_gpu_benchmark.png"
plt.savefig(out_png, dpi=180, facecolor=BG)
print(f"Saved {out_png}")
