#!/usr/bin/env python3
"""Generate heatmaps for E44 (alpha sweep) and E45 (K sweep, tau sweep) on e5-base."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

# E44: alpha sweep data (delta x100 vs cosine baseline)
tasks = ["NFCorpus", "ArguAna", "SciFact", "FiQA-2018"]

alpha_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
alpha_data = np.array([
    [1.23, 7.50, 0.30, 0.45],   # alpha=0.2
    [1.08, 9.57, 0.31, 0.40],   # alpha=0.3
    [1.33, 11.35, 0.08, 0.39],  # alpha=0.4
    [1.11, 12.55, 0.25, 0.01],  # alpha=0.5 (default)
    [0.92, 13.46, 0.36, -0.30], # alpha=0.6
    [0.54, 14.42, 0.17, -0.72], # alpha=0.7
])

# E45: K sweep data
K_values = [2, 3, 5, 8, 10]
K_data = np.array([
    [1.29, 13.57, 0.02, -1.01],  # K=2
    [1.11, 12.55, 0.25, 0.01],   # K=3 (default)
    [0.61, 10.57, -0.56, -0.34], # K=5
    [0.30, 9.63, -0.88, -0.92],  # K=8
    [0.05, 8.85, -1.72, -1.27],  # K=10
])

# E45: tau sweep data
tau_values = [0.02, 0.05, 0.10, 0.20, 0.50]
tau_data = np.array([
    [1.06, 16.07, 0.32, 0.34],  # tau=0.02
    [1.11, 12.55, 0.25, 0.01],  # tau=0.05 (default)
    [0.76, 8.67, -0.03, -0.08], # tau=0.10
    [0.53, 7.07, -0.21, -0.41], # tau=0.20
    [0.55, 6.48, -0.64, -0.58], # tau=0.50
])

out_dir = Path("figures")

def make_heatmap(data, row_labels, row_name, col_labels, title, filename, default_row_idx=None):
    """Create a clean heatmap with diverging colormap centered at 0."""
    fig, ax = plt.subplots(figsize=(4.2, 2.6))

    # Use a diverging colormap
    vmax = max(abs(data.min()), abs(data.max()))
    vmax = max(vmax, 1.0)  # at least +-1 range
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = plt.cm.RdYlGn

    im = ax.imshow(data, cmap=cmap, norm=norm, aspect='auto')

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label(r'$\Delta$ nDCG@10', fontsize=7)

    # Set ticks and labels
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels([t.replace("-2018", "").replace("Corpus", "Corpus") for t in col_labels], fontsize=7.5)
    ax.set_yticklabels([f"{row_name}={v}" for v in row_labels], fontsize=7.5)

    # Annotate cells
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            val = data[i, j]
            color = "white" if abs(val) > vmax * 0.55 else "black"
            # Mark default row
            fw = 'bold' if i == default_row_idx else 'normal'
            ax.text(j, i, f"{val:+.1f}", ha='center', va='center',
                    fontsize=6.5, color=color, fontweight=fw)

    # Mark the default row with a box
    if default_row_idx is not None:
        for j in range(len(col_labels)):
            ax.add_patch(plt.Rectangle((j - 0.5, default_row_idx - 0.5), 1, 1,
                                       fill=False, edgecolor='navy', lw=1.5))

    ax.set_title(title, fontsize=8, pad=4)
    ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
    plt.tight_layout()
    path = out_dir / filename
    fig.savefig(str(path), format='pdf', bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved {path}")

# Generate alpha heatmap (alpha x task)
make_heatmap(
    alpha_data,
    row_labels=alpha_values,
    row_name=r"$\alpha$",
    col_labels=tasks,
    title=r"(a) $\alpha$ sweep on e5-base, $\Delta$ nDCG@10 ($\times$100)",
    filename="heatmap_alpha.pdf",
    default_row_idx=3  # alpha=0.5
)

# Generate K heatmap
make_heatmap(
    K_data,
    row_labels=K_values,
    row_name="K",
    col_labels=tasks,
    title=r"(b) $K$ sweep on e5-base, $\Delta$ nDCG@10 ($\times$100)",
    filename="heatmap_K.pdf",
    default_row_idx=1  # K=3
)

# Generate tau heatmap
make_heatmap(
    tau_data,
    row_labels=tau_values,
    row_name=r"$\tau$",
    col_labels=tasks,
    title=r"(c) $\tau$ sweep on e5-base, $\Delta$ nDCG@10 ($\times$100)",
    filename="heatmap_tau.pdf",
    default_row_idx=1  # tau=0.05
)

# Now make a combined 3-panel figure
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

panels = [
    (alpha_data, alpha_values, r"$\alpha$", r"(a) $\alpha$ sweep", 3),
    (K_data, K_values, r"$K$", r"(b) $K$ sweep", 1),
    (tau_data, tau_values, r"$\tau$", r"(c) $\tau$ sweep", 1),
]

for ax, (data, row_labels, row_name, title, def_row) in zip(axes, panels):
    vmax = max(abs(data.min()), abs(data.max()))
    vmax = max(vmax, 1.0)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = plt.cm.RdYlGn

    im = ax.imshow(data, cmap=cmap, norm=norm, aspect='auto')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xticks(np.arange(len(tasks)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels([t.replace("-2018", "").replace("Corpus", ".") for t in tasks], fontsize=9)
    ax.set_yticklabels([f"{row_name}$={v}$" for v in row_labels], fontsize=9)

    for i in range(len(row_labels)):
        for j in range(len(tasks)):
            val = data[i, j]
            color = "white" if abs(val) > vmax * 0.55 else "black"
            fw = 'bold' if i == def_row else 'normal'
            ax.text(j, i, f"{val:+.1f}", ha='center', va='center',
                    fontsize=9, color=color, fontweight=fw)
    
    if def_row is not None:
        for j in range(len(tasks)):
            ax.add_patch(plt.Rectangle((j - 0.5, def_row - 0.5), 1, 1,
                                       fill=False, edgecolor='navy', lw=1.5))

    ax.set_title(title, fontsize=10, pad=5)

fig.suptitle(r"Parameter sensitivity on e5-base (full-BEIR), $\Delta$ nDCG@10 ($\times$100) vs cosine baseline. Bold row = paper default.", 
             fontsize=9, y=1.01)
plt.tight_layout()
combined_path = out_dir / "heatmap_ablation_e5base.pdf"
fig.savefig(str(combined_path), format='pdf', bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"Saved combined: {combined_path}")
print("Done.")
