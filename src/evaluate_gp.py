
"""
Visualization of Gaussian process
surrogate model performance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


df = pd.read_csv(
    "results/gp_predictions.csv"
)

output_dir = Path("results/figures/gp")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

targets = {
    "mean_rate": "Mean Etch Rate (nm/min)",
    "non_uniformity": "Non-uniformity (%)"
}


for target, label in targets.items():

    actual = df[f"{target}_actual"].to_numpy()

    predicted = df[
        f"{target}_predicted"
    ].to_numpy()

    std = df[f"{target}_std"].to_numpy()

    residual = actual - predicted

    # ======================================
    # 1. ACTUAL VS PREDICTED
    # ======================================

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(
        actual,
        predicted,
        alpha=0.6,
        s=18,
        label="GP predictions"
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect prediction"
    )

    ax.set_xlabel(f"Simulated {label}")
    ax.set_ylabel(f"Predicted {label}")
    ax.set_title(f"GP Parity Plot - {label}")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_parity.png",
        dpi=300
    )

    plt.close(fig)

    # ======================================
    # 2. RESIDUAL DISTRIBUTION
    # ======================================

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        residual,
        bins=30,
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Actual - Predicted")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Residual Distribution - {label}")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_residuals.png",
        dpi=300
    )

    plt.close(fig)

    # ======================================
    # 3. PREDICTION UNCERTAINTY
    # ======================================

    order = np.argsort(actual)

    # Display 60 evenly spaced samples
    indices = order[
        np.linspace(
            0, len(order) - 1, 60,
            dtype=int
        )
    ]

    x = np.arange(len(indices))

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        x,
        actual[indices],
        "ko",
        markersize=3,
        label="Physics simulation"
    )

    ax.plot(
        x,
        predicted[indices],
        color="tab:blue",
        label="GP prediction"
    )

    ax.fill_between(
        x,
        predicted[indices] - 1.96 * std[indices],
        predicted[indices] + 1.96 * std[indices],
        alpha=0.25,
        label="Nominal 95% interval"
    )

    ax.set_xlabel("Validation samples (sorted)")
    ax.set_ylabel(label)
    ax.set_title(f"GP Predictive Uncertainty - {label}")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_uncertainty.png",
        dpi=300
    )

    plt.close(fig)


print("GP evaluation completed!")
print(f"Six plots saved in: {output_dir}")
