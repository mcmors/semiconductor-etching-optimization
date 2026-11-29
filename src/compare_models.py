
"""
Compare validation performance of
Gaussian process and neural network models.
"""

import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


gp = pd.read_csv(
    "results/gp_metrics.csv"
)

nn = pd.read_csv(
    "results/nn_metrics.csv"
)

gp["model"] = "Gaussian Process"
nn["model"] = "Neural Network"

comparison = pd.concat(
    [gp, nn],
    ignore_index=True
)

columns = [
    "model",
    "target",
    "MAE",
    "RMSE",
    "R2",
    "MAPE_percent"
]

print("\n========== MODEL COMPARISON ==========")

print(
    comparison[columns]
    .round(6)
    .to_string(index=False)
)

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

output_dir = Path(
    "results/figures/comparison"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# Compare relative prediction errors
fig, ax = plt.subplots(figsize=(9, 6))

pivot = comparison.pivot(
    index="target",
    columns="model",
    values="MAPE_percent"
)

pivot.plot(
    kind="bar",
    ax=ax,
    rot=0
)

ax.set_ylabel("MAPE (%)")
ax.set_xlabel("Prediction Target")

ax.set_title(
    "Gaussian Process vs Neural Network"
)

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "model_error_comparison.png",
    dpi=300
)

plt.close(fig)

print("\nModel comparison completed!")
