
"""
Independent test evaluation of Gaussian process
and neural network semiconductor etching surrogates.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.preprocessing import FEATURES, TARGETS
from src.neural_network import EtchingNN


# ==========================================
# 1. LOAD INDEPENDENT TEST DATA
# ==========================================

test_df = pd.read_csv("data/processed/test.csv")

input_scaler = joblib.load(
    "models/input_scaler.joblib"
)

target_scaler = joblib.load(
    "models/target_scaler.joblib"
)

X_test = input_scaler.transform(
    test_df[FEATURES]
)

y_test = test_df[TARGETS].to_numpy()

records = []

predictions = test_df[
    ["simulation_id"] + FEATURES
].copy()

output_dir = Path("results/figures/testing")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. EVALUATION FUNCTION
# ==========================================

def evaluate(model_name, target, actual,
             predicted, std=None):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual, predicted
    )

    mape = 100 * np.mean(
        np.abs((actual - predicted) / actual)
    )

    coverage = np.nan

    if std is not None:

        coverage = 100 * np.mean(
            (actual >= predicted - 1.96 * std)
            & (actual <= predicted + 1.96 * std)
        )

    records.append({
        "model": model_name,
        "target": target,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE_percent": mape,
        "coverage_95_percent": coverage
    })


# ==========================================
# 3. GAUSSIAN PROCESS TESTING
# ==========================================

for i, target in enumerate(TARGETS):

    model = joblib.load(
        f"models/gp_{target}.joblib"
    )

    mean, std = model.predict(
        X_test,
        return_std=True
    )

    evaluate(
        "Gaussian Process",
        target,
        y_test[:, i],
        mean,
        std
    )

    predictions[f"{target}_actual"] = y_test[:, i]

    predictions[f"{target}_gp"] = mean

    predictions[f"{target}_gp_std"] = std


# ==========================================
# 4. NEURAL NETWORK TESTING
# ==========================================

torch.set_num_threads(4)

model = EtchingNN()

model.load_state_dict(
    torch.load(
        "models/etching_nn.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

X_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

with torch.inference_mode():

    scaled_predictions = model(
        X_tensor
    ).numpy()

nn_predictions = target_scaler.inverse_transform(
    scaled_predictions
)

for i, target in enumerate(TARGETS):

    evaluate(
        "Neural Network",
        target,
        y_test[:, i],
        nn_predictions[:, i]
    )

    predictions[f"{target}_nn"] = (
        nn_predictions[:, i]
    )


# ==========================================
# 5. SAVE RESULTS
# ==========================================

metrics = pd.DataFrame(records)

metrics.to_csv(
    "results/test_metrics.csv",
    index=False
)

predictions.to_csv(
    "results/test_predictions.csv",
    index=False
)


# ==========================================
# 6. TEST SET PARITY PLOTS
# ==========================================

labels = {
    "mean_rate": "Etch Rate (nm/min)",
    "non_uniformity": "Non-uniformity (%)"
}

for target in TARGETS:

    actual = predictions[f"{target}_actual"]

    gp = predictions[f"{target}_gp"]

    nn = predictions[f"{target}_nn"]

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        actual, gp,
        alpha=0.6,
        s=20,
        label="Gaussian Process"
    )

    ax.scatter(
        actual, nn,
        alpha=0.6,
        s=20,
        label="Neural Network"
    )

    lower = min(actual.min(), gp.min(), nn.min())

    upper = max(actual.max(), gp.max(), nn.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        "k--",
        label="Perfect prediction"
    )

    ax.set_xlabel(f"Simulated {labels[target]}")

    ax.set_ylabel(f"Predicted {labels[target]}")

    ax.set_title(f"Independent Testing: {labels[target]}")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{target}_test_parity.png",
        dpi=300
    )

    plt.close(fig)


print("\n========== INDEPENDENT TEST RESULTS ==========")

print(metrics.round(6).to_string(index=False))

print(f"\nTest samples: {len(test_df)}")

print("Independent model testing completed!")
