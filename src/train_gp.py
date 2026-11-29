
"""
Gaussian Process Regression surrogate models
for semiconductor plasma etching.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.gaussian_process import (
    GaussianProcessRegressor
)

from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.preprocessing import FEATURES, TARGETS


def train_gp_models():

    # ======================================
    # 1. LOAD DATA
    # ======================================

    train_df = pd.read_csv(
        "data/processed/train.csv"
    )

    val_df = pd.read_csv(
        "data/processed/validation.csv"
    )

    scaler = joblib.load(
        "models/input_scaler.joblib"
    )

    X_train = scaler.transform(
        train_df[FEATURES]
    )

    X_val = scaler.transform(
        val_df[FEATURES]
    )

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = []

    predictions = val_df[
        ["simulation_id"] + FEATURES
    ].copy()

    # ======================================
    # 2. TRAIN ONE GP FOR EACH TARGET
    # ======================================

    for target in TARGETS:

        print(f"\nTraining GP for: {target}")

        y_train = train_df[target].to_numpy()
        y_val = val_df[target].to_numpy()

        # Matern kernel with separate
        # length scales for each input
        kernel = ConstantKernel(
            constant_value=1.0,
            constant_value_bounds=(1e-3, 1e3)
        ) * Matern(
            length_scale=np.ones(4),
            length_scale_bounds=(1e-2, 1e3),
            nu=2.5
        )

        # Initialize Gaussian process
        model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=42
        )

        # ==================================
        # 3. MODEL TRAINING
        # ==================================

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = (
            time.perf_counter() - start
        )

        # ==================================
        # 4. PREDICTION AND UNCERTAINTY
        # ==================================

        start = time.perf_counter()

        y_pred, y_std = model.predict(
            X_val,
            return_std=True
        )

        prediction_time = (
            time.perf_counter() - start
        )

        # Nominal 95% predictive interval
        lower = y_pred - 1.96 * y_std
        upper = y_pred + 1.96 * y_std

        # ==================================
        # 5. EVALUATION METRICS
        # ==================================

        mae = mean_absolute_error(
            y_val, y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(y_val, y_pred)
        )

        r2 = r2_score(
            y_val, y_pred
        )

        mape = np.mean(
            np.abs((y_val - y_pred) / y_val)
        ) * 100

        coverage = np.mean(
            (y_val >= lower)
            & (y_val <= upper)
        ) * 100

        record = {
            "target": target,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "MAPE_percent": mape,
            "coverage_95_percent": coverage,
            "mean_uncertainty": np.mean(y_std),
            "training_time_s": training_time,
            "prediction_time_s": prediction_time
        }

        metrics.append(record)

        # Store predictions
        predictions[f"{target}_actual"] = y_val
        predictions[f"{target}_predicted"] = y_pred
        predictions[f"{target}_std"] = y_std
        predictions[f"{target}_lower"] = lower
        predictions[f"{target}_upper"] = upper
        predictions[f"{target}_residual"] = (
            y_val - y_pred
        )

        # ==================================
        # 6. SAVE TRAINED MODEL
        # ==================================

        model_path = (
            model_dir / f"gp_{target}.joblib"
        )

        joblib.dump(model, model_path)

        print("\n========== MODEL RESULTS ==========")

        print(f"Target:         {target}")
        print(f"MAE:            {mae:.6f}")
        print(f"RMSE:           {rmse:.6f}")
        print(f"R2:             {r2:.6f}")
        print(f"MAPE:           {mape:.4f}%")
        print(f"95% coverage:   {coverage:.2f}%")

        print(
            f"Training time:  "
            f"{training_time:.3f} seconds"
        )

        print(
            f"Prediction time: "
            f"{prediction_time:.6f} seconds"
        )

        print(f"Optimized kernel: {model.kernel_}")
        print(f"Model saved: {model_path}")

    # ======================================
    # 7. SAVE EVALUATION RESULTS
    # ======================================

    pd.DataFrame(metrics).to_csv(
        results_dir / "gp_metrics.csv",
        index=False
    )

    predictions.to_csv(
        results_dir / "gp_predictions.csv",
        index=False
    )

    print("\nGaussian process training completed!")


if __name__ == "__main__":
       train_gp_models()
