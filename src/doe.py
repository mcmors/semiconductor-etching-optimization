
"""
Design of Experiments using Latin Hypercube Sampling
for semiconductor plasma etching.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from scipy.stats import qmc
from src.simulator import simulate_wafer


# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================

N_SAMPLES = 2000
RANDOM_SEED = 42

PARAMETER_NAMES = [
    "pressure_mTorr",
    "power_W",
    "temperature_C",
    "flow_sccm"
]

LOWER_BOUNDS = [10, 100, 20, 20]
UPPER_BOUNDS = [100, 1000, 100, 200]


# ==========================================
# 2. LATIN HYPERCUBE SAMPLING
# ==========================================

def generate_samples(n_samples=N_SAMPLES):

    sampler = qmc.LatinHypercube(
        d=4,
        seed=RANDOM_SEED
    )

    # Generate samples between 0 and 1
    unit_samples = sampler.random(n=n_samples)

    # Scale samples to physical parameter ranges
    physical_samples = qmc.scale(
        unit_samples,
        LOWER_BOUNDS,
        UPPER_BOUNDS
    )

    return pd.DataFrame(
        physical_samples,
        columns=PARAMETER_NAMES
    )


# ==========================================
# 3. RUN PHYSICS SIMULATIONS
# ==========================================

def generate_dataset(n_samples=N_SAMPLES):

    start_time = time.perf_counter()

    samples = generate_samples(n_samples)

    records = []

    print("\n========================================")
    print("SEMICONDUCTOR ETCHING DOE")
    print("========================================")

    print(f"Number of simulations: {n_samples}")
    print("Sampling method: Latin Hypercube")
    print(f"Random seed: {RANDOM_SEED}")

    for index, row in samples.iterrows():

        inputs = row.to_dict()

        # Run the physics-based wafer simulation
        result = simulate_wafer(
            **inputs,
            etch_time=5.0,
            grid_size=201
        )

        record = {
            "simulation_id": index + 1,

            **inputs,

            "mean_rate": result["mean_rate"],
            "max_rate": result["max_rate"],
            "min_rate": result["min_rate"],
            "std_rate": result["std_rate"],

            "non_uniformity":
                result["non_uniformity"],

            "coefficient_variation":
                result["coefficient_variation"],

            "mean_depth": result["mean_depth"]
        }

        records.append(record)

        # Display simulation progress
        if (index + 1) % 100 == 0:
            print(
                f"Completed {index + 1}/{n_samples} "
                f"simulations"
            )

    dataset = pd.DataFrame(records)

    # ======================================
    # 4. DATA QUALITY CHECKS
    # ======================================

    assert len(dataset) == n_samples

    assert not dataset.isnull().any().any(), (
        "Dataset contains missing values!"
    )

    assert np.isfinite(
        dataset.to_numpy()
    ).all(), "Non-finite values detected!"

    assert (dataset["mean_rate"] > 0).all()

    assert (
        dataset["non_uniformity"] >= 0
    ).all()

    assert (
        dataset["max_rate"] >= dataset["mean_rate"]
    ).all()

    assert (
        dataset["mean_rate"] >= dataset["min_rate"]
    ).all()

    assert np.allclose(
        dataset["mean_depth"],
        dataset["mean_rate"] * 5.0
    )

    assert not dataset[
        PARAMETER_NAMES
    ].duplicated().any()

    # ======================================
    # 5. SAVE DATASET
    # ======================================

    output_dir = Path("data/raw")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "etching_dataset.csv"
    )

    dataset.to_csv(
        output_file,
        index=False
    )

    elapsed = time.perf_counter() - start_time

    # ======================================
    # 6. PRINT SUMMARY
    # ======================================

    print("\n========== DATASET SUMMARY ==========")

    print(f"Total samples: {len(dataset)}")
    print(f"Total columns: {len(dataset.columns)}")

    print(
        f"Simulation time: {elapsed:.2f} seconds"
    )

    print(
        f"Average time per simulation: "
        f"{elapsed / n_samples:.6f} seconds"
    )

    print("\n========== STATISTICS ==============")

    print(dataset.describe().round(3).to_string())

    print("\nAll data quality checks passed!")
    print(f"Dataset saved to: {output_file}")

    return dataset


if __name__ == "__main__":
    generate_dataset()
