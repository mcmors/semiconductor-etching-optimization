
"""
Visualization tools for semiconductor etching.
"""

from pathlib import Path

import numpy as np
import matplotlib

# Non-interactive backend for WSL
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_wafer(results):
    """Generate wafer maps and radial profiles."""

    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    X = results["X"] * 1000.0
    Y = results["Y"] * 1000.0

    extent = [
        X.min(), X.max(),
        Y.min(), Y.max()
    ]

    # ==========================================
    # 1. ETCH RATE MAP
    # ==========================================

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        results["etch_rate_map"],
        extent=extent,
        origin="lower",
        cmap="viridis"
    )

    fig.colorbar(
        image, ax=ax, label="Etch rate (nm/min)"
    )

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("Spatial Etch Rate - Silicon Wafer")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        output_dir / "wafer_etch_rate.png",
        dpi=300
    )

    plt.close(fig)

    # ==========================================
    # 2. ETCH DEPTH MAP
    # ==========================================

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        results["etch_depth_map"],
        extent=extent,
        origin="lower",
        cmap="plasma"
    )

    fig.colorbar(
        image, ax=ax, label="Etch depth (nm)"
    )

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("Spatial Etch Depth - Silicon Wafer")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        output_dir / "wafer_etch_depth.png",
        dpi=300
    )

    plt.close(fig)

    # ==========================================
    # 3. RADIAL ETCH RATE PROFILE
    # ==========================================

    rate_map = results["etch_rate_map"]
    center = rate_map.shape[0] // 2

    radial_distance = X[center, center:]
    radial_rate = rate_map[center, center:]

    valid = np.isfinite(radial_rate)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        radial_distance[valid],
        radial_rate[valid],
        linewidth=2,
        label="Radial etch rate"
    )

    ax.axhline(
        results["mean_rate"],
        linestyle="--",
        color="red",
        label="Wafer mean"
    )

    ax.set_xlabel("Radial distance (mm)")
    ax.set_ylabel("Etch rate (nm/min)")
    ax.set_title("Radial Etch Rate Distribution")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "radial_etch_rate.png",
        dpi=300
    )

    plt.close(fig)

    print("All three plots saved in results/figures/")
