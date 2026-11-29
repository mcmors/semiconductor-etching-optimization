
"""
One-Factor-at-a-Time sensitivity analysis
for semiconductor plasma etching.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.simulator import simulate_wafer


# Baseline operating conditions
BASELINE = {
    "pressure_mTorr": 30.0,
    "power_W": 500.0,
    "temperature_C": 60.0,
    "flow_sccm": 100.0
}


# Parameter ranges
PARAMETERS = {
    "pressure_mTorr": {
        "values": np.linspace(10, 100, 30),
        "label": "Chamber Pressure (mTorr)",
        "name": "pressure"
    },

    "power_W": {
        "values": np.linspace(100, 1000, 30),
        "label": "RF Power (W)",
        "name": "power"
    },

    "temperature_C": {
        "values": np.linspace(20, 100, 30),
        "label": "Wafer Temperature (C)",
        "name": "temperature"
    },

    "flow_sccm": {
        "values": np.linspace(20, 200, 30),
        "label": "Gas Flow Rate (sccm)",
        "name": "flow"
    }
}


def run_sensitivity_analysis():

    output_dir = Path("results/figures/sensitivity")
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path("data/processed")
    data_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Calculate baseline reference
    baseline_result = simulate_wafer(**BASELINE)

    # Loop over each process parameter
    for parameter, config in PARAMETERS.items():

        print(f"\nScanning {parameter}...")

        records = []

        for value in config["values"]:

            # Copy baseline parameters
            inputs = BASELINE.copy()

            # Vary only one parameter
            inputs[parameter] = float(value)

            # Run wafer simulation
            result = simulate_wafer(**inputs)

            record = {
                "varied_parameter": parameter,
                "parameter_value": value,
                **inputs,
                "mean_rate": result["mean_rate"],
                "max_rate": result["max_rate"],
                "min_rate": result["min_rate"],
                "non_uniformity": result["non_uniformity"],
                "mean_depth": result["mean_depth"]
            }

            records.append(record)
            all_results.append(record)

        df = pd.DataFrame(records)

        # ======================================
        # Generate sensitivity plots
        # ======================================

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 5)
        )

        # Etch rate
        axes[0].plot(
            df["parameter_value"],
            df["mean_rate"],
            linewidth=2,
            color="tab:blue"
        )

        axes[0].axvline(
            BASELINE[parameter],
            linestyle="--",
            color="gray",
            label="Baseline input"
        )

        axes[0].axhline(
            baseline_result["mean_rate"],
            linestyle=":",
            color="red",
            label="Baseline response"
        )

        axes[0].set_xlabel(config["label"])
        axes[0].set_ylabel("Mean Etch Rate (nm/min)")
        axes[0].set_title("Etch Rate Sensitivity")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        # Non-uniformity
        axes[1].plot(
            df["parameter_value"],
            df["non_uniformity"],
            linewidth=2,
            color="tab:orange"
        )

        axes[1].axvline(
            BASELINE[parameter],
            linestyle="--",
            color="gray",
            label="Baseline input"
        )

        axes[1].axhline(
            baseline_result["non_uniformity"],
            linestyle=":",
            color="red",
            label="Baseline response"
        )

        axes[1].set_xlabel(config["label"])
        axes[1].set_ylabel("Non-uniformity (%)")
        axes[1].set_title("Non-uniformity Sensitivity")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{config['name']}_sweep.png",
            dpi=300
        )

        plt.close(fig)

        print(
            f"Etch rate range: "
            f"{df['mean_rate'].min():.2f} - "
            f"{df['mean_rate'].max():.2f} nm/min"
        )

        print(
            f"Non-uniformity range: "
            f"{df['non_uniformity'].min():.2f} - "
            f"{df['non_uniformity'].max():.2f}%"
        )

    # Combine and save all simulation results
    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        data_dir / "sensitivity_results.csv",
        index=False
    )

    print("\nSensitivity analysis completed!")
    print(f"Total simulations: {len(results_df)}")
    print(f"Plots saved in: {output_dir}")
    print("Results saved in data/processed/")


if __name__ == "__main__":
    run_sensitivity_analysis()
