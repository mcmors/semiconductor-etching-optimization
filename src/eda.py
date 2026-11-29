
"""
Exploratory data analysis of the
semiconductor etching simulation dataset.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Load dataset
df = pd.read_csv(
    "data/raw/etching_dataset.csv"
)

output_dir = Path("results/figures/eda")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

features = [
    "pressure_mTorr",
    "power_W",
    "temperature_C",
    "flow_sccm"
]

targets = [
    "mean_rate",
    "non_uniformity"
]

labels = {
    "pressure_mTorr": "Pressure (mTorr)",
    "power_W": "RF Power (W)",
    "temperature_C": "Temperature (C)",
    "flow_sccm": "Gas Flow (sccm)",
    "mean_rate": "Mean Etch Rate (nm/min)",
    "non_uniformity": "Non-uniformity (%)"
}


# ==========================================
# 1. INPUT FEATURE DISTRIBUTIONS
# ==========================================

fig, axes = plt.subplots(
    2, 2, figsize=(12, 9)
)

for ax, feature in zip(axes.flat, features):

    ax.hist(
        df[feature],
        bins=25,
        edgecolor="black",
        alpha=0.8
    )

    ax.set_xlabel(labels[feature])
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.2)

fig.suptitle(
    "Latin Hypercube Input Distributions"
)

fig.tight_layout()

fig.savefig(
    output_dir / "input_distributions.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 2. TARGET DISTRIBUTIONS
# ==========================================

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

for ax, target in zip(axes, targets):

    ax.hist(
        df[target],
        bins=35,
        edgecolor="black",
        alpha=0.8
    )

    ax.set_xlabel(labels[target])
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.2)

fig.suptitle(
    "Simulation Target Distributions"
)

fig.tight_layout()

fig.savefig(
    output_dir / "target_distributions.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 3. CORRELATION MATRIX
# ==========================================

columns = features + targets

correlation = df[columns].corr()

fig, ax = plt.subplots(figsize=(9, 8))

image = ax.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(columns)))
ax.set_yticks(range(len(columns)))

ax.set_xticklabels(
    [labels[c] for c in columns],
    rotation=45,
    ha="right"
)

ax.set_yticklabels(
    [labels[c] for c in columns]
)

for i in range(len(columns)):
    for j in range(len(columns)):

        value = correlation.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.65
            else "black"
        )

fig.colorbar(
    image, ax=ax,
    label="Pearson Correlation"
)

ax.set_title(
    "Process Parameter Correlation Matrix"
)

fig.tight_layout()

fig.savefig(
    output_dir / "correlation_matrix.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 4. FEATURE-TARGET RELATIONSHIPS
# ==========================================

for target in targets:

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9)
    )

    for ax, feature in zip(axes.flat, features):

        ax.scatter(
            df[feature],
            df[target],
            s=10,
            alpha=0.35
        )

        ax.set_xlabel(labels[feature])
        ax.set_ylabel(labels[target])
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Process Parameters vs. {labels[target]}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_relationships.png",
        dpi=300
    )

    plt.close(fig)


# ==========================================
# 5. OPTIMIZATION OBJECTIVE SPACE
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

scatter = ax.scatter(
    df["non_uniformity"],
    df["mean_rate"],
    c=df["power_W"],
    cmap="viridis",
    s=15,
    alpha=0.7
)

fig.colorbar(
    scatter, ax=ax,
    label="RF Power (W)"
)

ax.set_xlabel("Non-uniformity (%)")
ax.set_ylabel("Mean Etch Rate (nm/min)")

ax.set_title(
    "Etch Rate vs. Non-uniformity"
)

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "objective_space.png",
    dpi=300
)

plt.close(fig)


print("\n========== CORRELATION MATRIX ==========")
print(correlation.round(3))

print("\nExploratory data analysis completed!")
print(f"Plots saved in: {output_dir}")
