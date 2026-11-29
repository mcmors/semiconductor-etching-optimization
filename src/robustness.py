
"""
Monte Carlo robustness verification of
optimized semiconductor etching recipes.
"""

import numpy as np
import pandas as pd

from scipy.stats import truncnorm, binomtest

from src.simulator import simulate_wafer


N_SAMPLES = 2000
SEED = 42

RATE_MIN = 100.0
NU_MAX = 6.0

FEATURES = [
    "pressure_mTorr",
    "power_W",
    "temperature_C",
    "flow_sccm"
]

LOWER = [10, 100, 20, 20]
UPPER = [100, 1000, 100, 200]

baseline = pd.DataFrame([{
    "recipe": "Baseline",
    "pressure_mTorr": 30.0,
    "power_W": 500.0,
    "temperature_C": 60.0,
    "flow_sccm": 100.0
}])

optimized = pd.read_csv(
    "results/optimized_recipes.csv"
)

recipes = pd.concat(
    [baseline, optimized],
    ignore_index=True
)

records = []


# ==========================================
# 1. UNCERTAINTY SAMPLING
# ==========================================

def sample(mean, std, lower, upper, rng):

    a = (lower - mean) / std

    b = (upper - mean) / std

    return truncnorm.rvs(
        a, b,
        loc=mean,
        scale=std,
        size=N_SAMPLES,
        random_state=rng
    )


# ==========================================
# 2. ROBUSTNESS SIMULATIONS
# ==========================================

for _, recipe in recipes.iterrows():

    # Common random seed for recipe comparisons
    rng = np.random.default_rng(SEED)

    name = recipe["recipe"]

    print(f"\nEvaluating: {name}")

    means = [
        float(recipe[f])
        for f in FEATURES
    ]

    # Illustrative process tolerances
    stds = [
        0.05 * means[0],
        0.05 * means[1],
        2.0,
        0.05 * means[3]
    ]

    samples = {}

    for i, feature in enumerate(FEATURES):

        samples[feature] = sample(
            means[i],
            stds[i],
            LOWER[i],
            UPPER[i],
            rng
        )

    samples["alpha_F"] = sample(
        0.15, 0.02, 0.0, 1.0, rng
    )

    samples["alpha_i"] = sample(
        0.25, 0.03, 0.0, 1.0, rng
    )

    rate = []
    nu = []

    for inputs in pd.DataFrame(
        samples
    ).to_dict("records"):

        result = simulate_wafer(**inputs)

        rate.append(result["mean_rate"])

        nu.append(result["non_uniformity"])

    rate = np.array(rate)

    nu = np.array(nu)

    passed = (
        (rate >= RATE_MIN)
        & (nu <= NU_MAX)
    )

    successes = int(passed.sum())

    interval = binomtest(
        successes, N_SAMPLES
    ).proportion_ci(
        confidence_level=0.95
    )

    records.append({
        "recipe": name,

        "mean_rate": rate.mean(),

        "rate_std": rate.std(ddof=1),

        "rate_lower_95":
            np.percentile(rate, 2.5),

        "rate_upper_95":
            np.percentile(rate, 97.5),

        "mean_non_uniformity": nu.mean(),

        "non_uniformity_std":
            nu.std(ddof=1),

        "nu_lower_95":
            np.percentile(nu, 2.5),

        "nu_upper_95":
            np.percentile(nu, 97.5),

        "reliability_percent":
            100 * passed.mean(),

        "reliability_lower_95":
            100 * interval.low,

        "reliability_upper_95":
            100 * interval.high
    })

results = pd.DataFrame(records)

results.to_csv(
    "results/robustness_results.csv",
    index=False
)

print("\n========== ROBUSTNESS RESULTS ==========")

print(results.round(4).to_string(index=False))

print("\nRobustness verification completed!")
