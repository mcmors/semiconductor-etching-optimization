
"""
Estimate the probability of meeting
illustrative semiconductor process specifications.
"""

import numpy as np
import pandas as pd

from scipy.stats import binomtest


df = pd.read_csv(
    "data/processed/uncertainty_samples.csv"
)

RATE_MIN = 100.0
NU_MAX = 6.0

records = []

for scenario, group in df.groupby("scenario"):

    rate_pass = (
        group["mean_rate"] >= RATE_MIN
    )

    uniformity_pass = (
        group["non_uniformity"] <= NU_MAX
    )

    both_pass = (
        rate_pass & uniformity_pass
    )

    n = len(group)
    successes = int(both_pass.sum())

    interval = binomtest(
        successes, n
    ).proportion_ci(
        confidence_level=0.95
    )

    records.append({
        "scenario": scenario,
        "samples": n,
        "rate_pass_percent":
            100 * rate_pass.mean(),

        "uniformity_pass_percent":
            100 * uniformity_pass.mean(),

        "joint_pass_percent":
            100 * both_pass.mean(),

        "joint_lower_95":
            100 * interval.low,

        "joint_upper_95":
            100 * interval.high,

        "failure_percent":
            100 * (~both_pass).mean()
    })

results = pd.DataFrame(records)

results.to_csv(
    "results/process_reliability.csv",
    index=False
)

print("\n========== PROCESS RELIABILITY ==========")

print(f"Minimum etch rate: {RATE_MIN} nm/min")
print(f"Maximum non-uniformity: {NU_MAX}%")

print(results.round(4).to_string(index=False))
