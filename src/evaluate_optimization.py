
"""
Evaluate optimized semiconductor process recipes
relative to the original baseline conditions.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.simulator import simulate_wafer
from src.preprocessing import FEATURES


BASELINE = {
    "pressure_mTorr": 30.0,
    "power_W": 500.0,
    "temperature_C": 60.0,
    "flow_sccm": 100.0
}

baseline = simulate_wafer(**BASELINE)

recipes = pd.read_csv(
    "results/optimized_recipes.csv"
)

records = []

output_dir = Path("results/figures/optimization")


# ==========================================
# 1. VERIFY OPTIMIZED RECIPES
# ==========================================

for _, row in recipes.iterrows():

    inputs = {
        feature: float(row[feature])
        for feature in FEATURES
    }

    result = simulate_wafer(
        **inputs,
        grid_size=201
    )

    rate = result["mean_rate"]

    nu = result["non_uniformity"]

    rate_improvement = 100 * (
        rate - baseline["mean_rate"]
    ) / baseline["mean_rate"]

    nu_reduction = 100 * (
        baseline["non_uniformity"] - nu
    ) / baseline["non_uniformity"]

    records.append({
        "recipe": row["recipe"],

        **inputs,

        "mean_rate": rate,

        "non_uniformity": nu,

        "mean_depth": result["mean_depth"],

        "rate_improvement_percent":
            rate_improvement,

        "non_uniformity_reduction_percent":
            nu_reduction
    })

results = pd.DataFrame(records)

results.to_csv(
    "results/optimization_improvements.csv",
    index=False
)


# ==========================================
# 2. COMPARE WAFER MAPS
# ==========================================

balanced = recipes.loc[
    recipes["recipe"] == "Balanced recipe"
].iloc[0]

optimized_inputs = {
    feature: float(balanced[feature])
    for feature in FEATURES
}

optimized = simulate_wafer(
    **optimized_inputs
)

maps = [
    baseline["etch_rate_map"],
    optimized["etch_rate_map"]
]

# Shared color scale for fair comparison
vmin = min(np.nanmin(m) for m in maps)
vmax = max(np.nanmax(m) for m in maps)

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6),
    constrained_layout=True
)

for ax, rate_map, title in zip(
    axes,
    maps,
    ["Baseline", "Balanced Optimized Recipe"]
):

    image = ax.imshow(
        rate_map,
        extent=[-150, 150, -150, 150],
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_aspect("equal")

fig.colorbar(
    image,
    ax=axes,
    label="Etch Rate (nm/min)"
)

fig.savefig(
    output_dir / "baseline_vs_optimized_wafer.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 3. RADIAL PROFILE COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(9, 6))

for result, label in [
    (baseline, "Baseline"),
    (optimized, "Optimized")
]:

    rate_map = result["etch_rate_map"]

    center = rate_map.shape[0] // 2

    radius = result["X"][
        center, center:
    ] * 1000

    rate = rate_map[center, center:]

    # Normalize to center rate
    relative_rate = 100 * rate / rate[0]

    ax.plot(
        radius,
        relative_rate,
        linewidth=2,
        label=label
    )

ax.set_xlabel("Radial Distance (mm)")

ax.set_ylabel("Relative Etch Rate (%)")

ax.set_title("Baseline vs Optimized Uniformity")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "optimized_radial_profile.png",
    dpi=300
)

plt.close(fig)


print("\n========== BASELINE PERFORMANCE ==========")

print(f"Mean rate: {baseline['mean_rate']:.4f}")

print(
    f"Non-uniformity: "
    f"{baseline['non_uniformity']:.4f}%"
)

print("\n========== OPTIMIZATION IMPROVEMENTS ==========")

print(results.round(4).to_string(index=False))
