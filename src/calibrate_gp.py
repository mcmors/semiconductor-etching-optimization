
"""
Evaluate Gaussian process uncertainty calibration
using validation predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


df = pd.read_csv(
    "results/gp_predictions.csv"
)

targets = [
    "mean_rate",
    "non_uniformity"
]

confidence_levels = np.array([
    0.50,
    0.60,
    0.70,
    0.80,
    0.85,
    0.90,
    0.95,
    0.99
])

output_dir = Path(
    "results/figures/uncertainty"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

records = []

fig, ax = plt.subplots(figsize=(8, 7))


for target in targets:

    actual = df[
        f"{target}_actual"
    ].to_numpy()

    predicted = df[
        f"{target}_predicted"
    ].to_numpy()

    std = df[
        f"{target}_std"
    ].to_numpy()

    empirical_coverage = []

    for confidence in confidence_levels:

        # Gaussian quantile
        z = norm.ppf(
            (1 + confidence) / 2
        )

        lower = predicted - z * std
        upper = predicted + z * std

        coverage = np.mean(
            (actual >= lower)
            & (actual <= upper)
        )

        empirical_coverage.append(coverage)

        records.append({
            "target": target,
            "nominal_coverage": confidence,
            "empirical_coverage": coverage,
            "calibration_error":
                abs(confidence - coverage)
        })

    ax.plot(
        confidence_levels * 100,
        np.array(empirical_coverage) * 100,
        marker="o",
        linewidth=2,
        label=target
    )

    # Standardized prediction errors
    standardized_error = (
        (actual - predicted)
        / np.maximum(std, 1e-12)
    )

    print(f"\nTarget: {target}")

    print(
        f"Standardized error mean: "
        f"{standardized_error.mean():.4f}"
    )

    print(
        f"Standardized error std: "
        f"{standardized_error.std(ddof=1):.4f}"
    )


# Perfect calibration reference
ax.plot(
    [50, 100],
    [50, 100],
    "k--",
    label="Perfect calibration"
)

ax.set_xlabel("Nominal Coverage (%)")
ax.set_ylabel("Empirical Coverage (%)")

ax.set_title(
    "Gaussian Process Uncertainty Calibration"
)

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "gp_calibration.png",
    dpi=300
)

plt.close(fig)


calibration = pd.DataFrame(records)

calibration.to_csv(
    "results/gp_calibration.csv",
    index=False
)

print("\n========== CALIBRATION RESULTS ==========")

print(
    calibration.round(4).to_string(index=False)
)

print("\nMean absolute calibration error:")

print(
    calibration.groupby("target")[
        "calibration_error"
    ].mean() * 100
)

print("\nGP calibration evaluation completed!")
