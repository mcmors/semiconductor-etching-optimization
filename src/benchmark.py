
"""
Computational performance benchmarking
of physics and machine learning models.
"""

import time

import numpy as np
import pandas as pd
import joblib
import torch

from threadpoolctl import threadpool_limits

from src.preprocessing import FEATURES, TARGETS
from src.neural_network import EtchingNN
from src.simulator import simulate_wafer


N_REPEATS = 5

torch.set_num_threads(4)


# ==========================================
# 1. LOAD MODELS AND TEST DATA
# ==========================================

test_df = pd.read_csv("data/processed/test.csv")

X = test_df[FEATURES].to_numpy()

input_scaler = joblib.load(
    "models/input_scaler.joblib"
)

target_scaler = joblib.load(
    "models/target_scaler.joblib"
)

gp_rate = joblib.load(
    "models/gp_mean_rate.joblib"
)

gp_nu = joblib.load(
    "models/gp_non_uniformity.joblib"
)

nn_model = EtchingNN()

nn_model.load_state_dict(
    torch.load(
        "models/etching_nn.pt",
        map_location="cpu",
        weights_only=True
    )
)

nn_model.eval()


# ==========================================
# 2. DEFINE PREDICTION FUNCTIONS
# ==========================================

def physics_predict(inputs):

    outputs = []

    for row in inputs:

        params = dict(zip(FEATURES, row))

        result = simulate_wafer(
            **params,
            grid_size=201
        )

        outputs.append([
            result["mean_rate"],
            result["non_uniformity"]
        ])

    return np.array(outputs)


def gp_predict(inputs):

    df = pd.DataFrame(
        inputs, columns=FEATURES
    )

    scaled = input_scaler.transform(df)

    return np.column_stack([
        gp_rate.predict(scaled),
        gp_nu.predict(scaled)
    ])


def gp_uncertainty_predict(inputs):

    df = pd.DataFrame(
        inputs, columns=FEATURES
    )

    scaled = input_scaler.transform(df)

    rate, rate_std = gp_rate.predict(
        scaled, return_std=True
    )

    nu, nu_std = gp_nu.predict(
        scaled, return_std=True
    )

    return np.column_stack([
        rate, nu, rate_std, nu_std
    ])


def nn_predict(inputs):

    df = pd.DataFrame(
        inputs, columns=FEATURES
    )

    scaled = input_scaler.transform(df)

    tensor = torch.tensor(
        scaled, dtype=torch.float32
    )

    with torch.inference_mode():

        outputs = nn_model(tensor).numpy()

    return target_scaler.inverse_transform(
        outputs
    )


# ==========================================
# 3. BENCHMARK FUNCTION
# ==========================================

def benchmark(function, inputs):

    # Warm-up before timing
    function(inputs[:1])

    times = []

    for _ in range(N_REPEATS):

        start = time.perf_counter()

        function(inputs)

        elapsed = time.perf_counter() - start

        times.append(elapsed)

    return np.median(times)


# ==========================================
# 4. RUN BENCHMARK
# ==========================================

methods = {
    "Physics Simulator": physics_predict,
    "Gaussian Process": gp_predict,
    "GP with Uncertainty": gp_uncertainty_predict,
    "Neural Network": nn_predict
}

records = []

with threadpool_limits(limits=4):

    for batch_size in [1, 10, 100, len(X)]:

        inputs = X[:batch_size]

        physics_time = benchmark(
            physics_predict, inputs
        )

        print(f"\nBatch size: {batch_size}")

        for name, function in methods.items():

            if name == "Physics Simulator":

                elapsed = physics_time

            else:

                elapsed = benchmark(
                    function, inputs
                )

            records.append({
                "model": name,
                "batch_size": batch_size,
                "runtime_s": elapsed,

                "time_per_sample_ms":
                    elapsed / batch_size * 1000,

                "samples_per_second":
                    batch_size / elapsed,

                "speedup":
                    physics_time / elapsed
            })

results = pd.DataFrame(records)

results.to_csv(
    "results/computational_benchmark.csv",
    index=False
)

print("\n========== COMPUTATIONAL BENCHMARK ==========")

print(results.round(6).to_string(index=False))

print("\nBenchmark completed!")
