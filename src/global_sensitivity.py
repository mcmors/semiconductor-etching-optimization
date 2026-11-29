
"""
Sobol global sensitivity analysis for
semiconductor plasma etching.

Computes first-order, total-order and
second-order sensitivity indices.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

from src.simulator import simulate_wafer


# ==========================================
# 1. SIMULATION CONFIGURATION
# ==========================================

N_BASE = 2048
SEED = 42

PROBLEM = {
    "num_vars": 6,

    "names": [
        "pressure_mTorr",
        "power_W",
        "temperature_C",
        "flow_sccm",
        "alpha_F",
        "alpha_i"
    ],

    "bounds": [
        [10, 100],
        [100, 1000],
        [20, 100],
        [20, 200],
        [0.10, 0.20],
        [0.15, 0.35]
    ]
}

LABELS = [
    "Pressure",
    "RF Power",
    "Temperature",
    "Gas Flow",
    "Radical Edge Loss",
    "Ion Edge Loss"
]

TARGETS = [
    "mean_rate",
    "non_uniformity"
]

OUTPUT_DIR = Path(
    "results/figures/sobol"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. GENERATE SOBOL SAMPLES
# ==========================================

def generate_samples():

    samples = sobol_sample.sample(
        PROBLEM,
        N_BASE,
        calc_second_order=True,
        scramble=True,
        seed=SEED
    )

    print("\n========== SOBOL SAMPLING ==========")

    print(f"Number of parameters: {PROBLEM['num_vars']}")
    print(f"Base sample size: {N_BASE}")
    print(f"Total simulations: {len(samples)}")

    return samples


# ==========================================
# 3. RUN PHYSICS SIMULATIONS
# ==========================================

def evaluate_samples(samples):

    start = time.perf_counter()

    outputs = np.zeros(
        (len(samples), len(TARGETS))
    )

    for index, sample in enumerate(samples):

        inputs = dict(
            zip(PROBLEM["names"], sample)
        )

        result = simulate_wafer(
            **inputs,
            etch_time=5.0,
            grid_size=201
        )

        outputs[index, 0] = result[
            "mean_rate"
        ]

        outputs[index, 1] = result[
            "non_uniformity"
        ]

        if (index + 1) % 2000 == 0:

            print(
                f"Completed {index+1}/"
                f"{len(samples)} simulations"
            )

    assert np.isfinite(outputs).all()

    elapsed = time.perf_counter() - start

    print(
        f"\nSimulation time: "
        f"{elapsed:.2f} seconds"
    )

    return outputs


# ==========================================
# 4. COMPUTE SOBOL INDICES
# ==========================================

def calculate_indices(outputs):

    records = []
    interactions = []

    for index, target in enumerate(TARGETS):

        print(f"\nAnalyzing: {target}")

        Si = sobol_analyze.analyze(
            PROBLEM,
            outputs[:, index],
            calc_second_order=True,
            num_resamples=500,
            conf_level=0.95,
            print_to_console=False,
            seed=SEED
        )

        for i, parameter in enumerate(
            PROBLEM["names"]
        ):

            records.append({
                "target": target,
                "parameter": parameter,

                "S1": Si["S1"][i],
                "S1_conf": Si["S1_conf"][i],

                "ST": Si["ST"][i],
                "ST_conf": Si["ST_conf"][i],

                "interaction_effect":
                    Si["ST"][i] - Si["S1"][i]
            })

        # Second-order interactions
        for i in range(PROBLEM["num_vars"]):

            for j in range(
                i + 1, PROBLEM["num_vars"]
            ):

                interactions.append({
                    "target": target,

                    "parameter_1":
                        PROBLEM["names"][i],

                    "parameter_2":
                        PROBLEM["names"][j],

                    "S2": Si["S2"][i, j],

                    "S2_conf":
                        Si["S2_conf"][i, j]
                })

        print(
            f"Sum of first-order indices: "
            f"{np.sum(Si['S1']):.4f}"
        )

        print(
            f"Sum of total-order indices: "
            f"{np.sum(Si['ST']):.4f}"
        )

        plot_indices(Si, target)
        plot_interactions(Si, target)

    return (
        pd.DataFrame(records),
        pd.DataFrame(interactions)
    )


# ==========================================
# 5. PLOT FIRST AND TOTAL ORDER INDICES
# ==========================================

def plot_indices(Si, target):

    x = np.arange(len(LABELS))
    width = 0.36

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        x - width / 2,
        Si["S1"],
        width,
        yerr=Si["S1_conf"],
        capsize=4,
        label="First-order (S1)"
    )

    ax.bar(
        x + width / 2,
        Si["ST"],
        width,
        yerr=Si["ST_conf"],
        capsize=4,
        label="Total-order (ST)"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        LABELS,
        rotation=25,
        ha="right"
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_ylabel("Sobol Sensitivity Index")

    ax.set_title(
        f"Global Sensitivity Analysis: {target}"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{target}_sobol.png",
        dpi=300
    )

    plt.close(fig)


# ==========================================
# 6. PLOT SECOND-ORDER INTERACTIONS
# ==========================================

def plot_interactions(Si, target):

    n = PROBLEM["num_vars"]

    matrix = np.full((n, n), np.nan)

    for i in range(n):

        for j in range(i + 1, n):

            matrix[i, j] = Si["S2"][i, j]
            matrix[j, i] = Si["S2"][i, j]

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    limit = max(
        np.nanmax(np.abs(matrix)),
        1e-6
    )

    image = ax.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit
    )

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        LABELS,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(LABELS)

    for i in range(n):

        for j in range(n):

            if np.isfinite(matrix[i, j]):

                ax.text(
                    j, i,
                    f"{matrix[i,j]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=9
                )

    fig.colorbar(
        image,
        ax=ax,
        label="Second-order Sobol Index"
    )

    ax.set_title(
        f"Parameter Interactions: {target}"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        f"{target}_interactions.png",
        dpi=300
    )

    plt.close(fig)


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

def main():

    samples = generate_samples()

    outputs = evaluate_samples(samples)

    # Save simulation inputs and outputs
    dataset = pd.DataFrame(
        samples,
        columns=PROBLEM["names"]
    )

    for i, target in enumerate(TARGETS):

        dataset[target] = outputs[:, i]

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(
        "data/processed/sobol_samples.csv",
        index=False
    )

    # Compute sensitivity indices
    indices, interactions = calculate_indices(
        outputs
    )

    indices.to_csv(
        "results/sobol_indices.csv",
        index=False
    )

    interactions.to_csv(
        "results/sobol_interactions.csv",
        index=False
    )

    print("\n========== SOBOL RESULTS ==========")

    for target in TARGETS:

        subset = indices[
            indices["target"] == target
        ].sort_values(
            "ST",
            ascending=False
        )

        print(f"\nTarget: {target}")

        print(
            subset.round(5).to_string(
                index=False
            )
        )

    print("\n========== TOP INTERACTIONS ==========")

    for target in TARGETS:

        subset = interactions[
            interactions["target"] == target
        ].sort_values(
            "S2",
            ascending=False
        )

        print(f"\nTarget: {target}")

        print(
            subset.head(5).round(5).to_string(
                index=False
            )
        )

    print("\nGlobal sensitivity analysis completed!")
    print(f"Plots saved in: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()
