
"""
Monte Carlo uncertainty propagation for
semiconductor plasma etching.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import truncnorm

from src.simulator import simulate_wafer


# ==========================================
# 1. CONFIGURATION
# ==========================================

N_SAMPLES = 10000
SEED = 42

PARAMETERS = {
    "pressure_mTorr": (30.0, 1.5, 10, 100),
    "power_W": (500.0, 25.0, 100, 1000),
    "temperature_C": (60.0, 2.0, 20, 100),
    "flow_sccm": (100.0, 5.0, 20, 200),

    # Spatial model uncertainty
    "alpha_F": (0.15, 0.02, 0.0, 1.0),
    "alpha_i": (0.25, 0.03, 0.0, 1.0)
}

PROCESS_PARAMETERS = [
    "pressure_mTorr",
    "power_W",
    "temperature_C",
    "flow_sccm"
]

PHYSICAL_PARAMETERS = [
    "alpha_F",
    "alpha_i"
]

OUTPUTS = [
    "mean_rate",
    "non_uniformity",
    "mean_depth"
]


# ==========================================
# 2. GENERATE UNCERTAIN INPUTS
# ==========================================

def sample_parameters(
    scenario,
    n_samples=N_SAMPLES
):

    rng = np.random.default_rng(SEED)

    samples = {}

    if scenario == "process":

        active = PROCESS_PARAMETERS

    elif scenario == "physical":

        active = PHYSICAL_PARAMETERS

    elif scenario == "combined":

        active = (
            PROCESS_PARAMETERS
            + PHYSICAL_PARAMETERS
        )

    else:

        raise ValueError("Unknown scenario")

    for name, config in PARAMETERS.items():

        mean, std, lower, upper = config

        if name in active:

            # Standardized truncation limits
            a = (lower - mean) / std
            b = (upper - mean) / std

            samples[name] = truncnorm.rvs(
                a,
                b,
                loc=mean,
                scale=std,
                size=n_samples,
                random_state=rng
            )

        else:

            samples[name] = np.full(
                n_samples, mean
            )

    return pd.DataFrame(samples)


# ==========================================
# 3. RUN MONTE CARLO SIMULATIONS
# ==========================================

def run_monte_carlo(scenario):

    print(f"\nRunning scenario: {scenario}")

    samples = sample_parameters(scenario)

    records = []

    start = time.perf_counter()

    for index, row in enumerate(
        samples.to_dict("records")
    ):

        result = simulate_wafer(
            **row,
            etch_time=5.0,
            grid_size=201
        )

        records.append({
            "sample_id": index + 1,
            "scenario": scenario,

            **row,

            "mean_rate":
                result["mean_rate"],

            "non_uniformity":
                result["non_uniformity"],

            "mean_depth":
                result["mean_depth"]
        })

        if (index + 1) % 1000 == 0:

            print(
                f"Completed {index+1}/{N_SAMPLES}"
            )

    elapsed = time.perf_counter() - start

    print(f"Simulation time: {elapsed:.2f} s")

    return pd.DataFrame(records)


# ==========================================
# 4. STATISTICAL ANALYSIS
# ==========================================

def summarize_uncertainty(df):

    records = []

    for scenario, group in df.groupby("scenario"):

        for target in OUTPUTS:

            values = group[target].to_numpy()

            mean = np.mean(values)
            std = np.std(values, ddof=1)

            lower = np.percentile(values, 2.5)
            upper = np.percentile(values, 97.5)

            records.append({
                "scenario": scenario,
                "target": target,
                "mean": mean,
                "std": std,
                "median": np.median(values),
                "min": np.min(values),
                "max": np.max(values),
                "lower_95": lower,
                "upper_95": upper,
                "CV_percent": 100 * std / mean
            })

    return pd.DataFrame(records)


# ==========================================
# 5. GENERATE UNCERTAINTY PLOTS
# ==========================================

def plot_uncertainty(df):

    output_dir = Path(
        "results/figures/uncertainty"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = {
        "mean_rate":
            "Mean Etch Rate (nm/min)",

        "non_uniformity":
            "Non-uniformity (%)",

        "mean_depth":
            "Mean Etch Depth (nm)"
    }

    scenarios = [
        "process",
        "physical",
        "combined"
    ]

    for target in OUTPUTS:

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        bins = np.linspace(
            df[target].min(),
            df[target].max(),
            70
        )

        for scenario in scenarios:

            values = df.loc[
                df["scenario"] == scenario,
                target
            ]

            ax.hist(
                values,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                label=scenario.capitalize()
            )

        ax.set_xlabel(labels[target])
        ax.set_ylabel("Probability Density")

        ax.set_title(
            f"Uncertainty Propagation: "
            f"{labels[target]}"
        )

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{target}_uncertainty.png",
            dpi=300
        )

        plt.close(fig)


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

def main():

    results = []

    for scenario in [
        "process",
        "physical",
        "combined"
    ]:

        results.append(
            run_monte_carlo(scenario)
        )

    df = pd.concat(
        results,
        ignore_index=True
    )

    assert np.isfinite(
        df[OUTPUTS].to_numpy()
    ).all()

    summary = summarize_uncertainty(df)

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("results").mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        "data/processed/uncertainty_samples.csv",
        index=False
    )

    summary.to_csv(
        "results/uncertainty_summary.csv",
        index=False
    )

    plot_uncertainty(df)

    print("\n========== UNCERTAINTY SUMMARY ==========")

    print(
        summary.round(4).to_string(index=False)
    )

    print(f"\nTotal simulations: {len(df)}")

    print("Uncertainty quantification completed!")


if __name__ == "__main__":

    main()
