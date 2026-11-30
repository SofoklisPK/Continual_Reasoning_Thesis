"""Thesis Chapter 7 figures comparing two formulations of the same conjunction in LTN:
AndProd(a, b) = a * b against the p-mean-error aggregator with p = 5.

Writes AndProd_vs_PMeanErrorP5.png (side-by-side contours) and
AndProd_PMeanErrorP5_Diff.png (absolute difference) to the current directory.

Usage:
    python plot_andprod_vs_pmean.py
"""
import ltn
import matplotlib.pyplot as plt
import numpy as np
import torch

RESOLUTION = 50

and_prod = ltn.fuzzy_ops.AndProd()
pmean_error = ltn.fuzzy_ops.AggregPMeanError(p=5)

x = np.linspace(0, 1, RESOLUTION)
y = np.linspace(0, 1, RESOLUTION)
X, Y = np.meshgrid(x, y)
Z_and = np.zeros_like(X)
Z_pmean = np.zeros_like(X)
for i in range(RESOLUTION):
    for j in range(RESOLUTION):
        tx = torch.tensor(X[i, j], dtype=torch.float32)
        ty = torch.tensor(Y[i, j], dtype=torch.float32)
        Z_and[i, j] = and_prod(tx, ty).item()
        Z_pmean[i, j] = pmean_error(torch.stack([tx, ty])).item()

# Side-by-side contour plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
for ax, Z, cmap, label, title in [
    (ax1, Z_and, "viridis", "AndProd Value", "AndProd - 2D Contour Plot\n(Product-based AND operation)"),
    (ax2, Z_pmean, "plasma", "PmeanError Value", "PmeanError - 2D Contour Plot\n(P-Mean Error aggregator)"),
]:
    filled = ax.contourf(X, Y, Z, levels=20, cmap=cmap, alpha=0.8)
    lines = ax.contour(X, Y, Z, levels=10, colors="white", linewidths=0.5, alpha=0.7)
    ax.clabel(lines, inline=True, fontsize=8, fmt="%.2f")
    ax.set_xlabel("Input X", fontsize=12)
    ax.set_ylabel("Input Y", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(filled, ax=ax)
    cbar.set_label(label, rotation=270, labelpad=15)
plt.suptitle("2D Contour Comparison of LTN Fuzzy Operations", fontsize=16, fontweight="bold")
plt.tight_layout()
fig.savefig("AndProd_vs_PMeanErrorP5.png", dpi=150)

# Absolute difference
Z_diff = np.abs(Z_pmean - Z_and)
fig2, ax = plt.subplots(figsize=(12, 8))
filled = ax.contourf(X, Y, Z_diff, levels=20, cmap="coolwarm", alpha=0.8)
lines = ax.contour(X, Y, Z_diff, levels=10, colors="black", linewidths=0.5, alpha=0.7)
ax.clabel(lines, inline=True, fontsize=8, fmt="%.3f")
ax.set_xlabel("Input X", fontsize=12)
ax.set_ylabel("Input Y", fontsize=12)
ax.set_title("Absolute Difference - 2D Contour\n(Darker = More Different)", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
cbar = plt.colorbar(filled, ax=ax)
cbar.set_label("Absolute Difference", rotation=270, labelpad=15)
plt.tight_layout()
fig2.savefig("AndProd_PMeanErrorP5_Diff.png", dpi=150)

print(f"max |difference| = {Z_diff.max():.4f}")
