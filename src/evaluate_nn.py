
"""
Evaluate and visualize neural network performance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


output_dir = Path("results/figures/nn")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

history = pd.read_csv(
    "results/nn_training_history.csv"
)

predictions = pd.read_csv(
    "results/nn_predictions.csv"
)


# ==========================================
# 1. TRAINING AND VALIDATION LOSS
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.semilogy(
    history["epoch"],
    history["train_loss"],
    label="Training loss"
)

ax.semilogy(
    history["epoch"],
    history["val_loss"],
    label="Validation loss"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Mean Squared Error")
ax.set_title("Neural Network Learning Curve")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "learning_curve.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 2. PARITY AND RESIDUAL PLOTS
# ==========================================

targets = {
    "mean_rate": "Etch Rate (nm/min)",
    "non_uniformity": "Non-uniformity (%)"
}


for target, label in targets.items():

    actual = predictions[
        f"{target}_actual"
    ]

    predicted = predictions[
        f"{target}_predicted"
    ]

    residual = actual - predicted

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(
        actual,
        predicted,
        alpha=0.6,
        s=18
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
    ax.set_title(f"Neural Network - {label}")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_parity.png",
        dpi=300
    )

    plt.close(fig)

    # Residual distribution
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
    ax.set_title(f"NN Residuals - {label}")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_residuals.png",
        dpi=300
    )

    plt.close(fig)


print("Neural network evaluation completed!")
print(f"Plots saved in: {output_dir}")
