
"""
Train a PyTorch neural network surrogate
for semiconductor plasma etching.
"""

from pathlib import Path
import time
import copy

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.neural_network import EtchingNN
from src.preprocessing import FEATURES, TARGETS


# ==========================================
# 1. TRAINING CONFIGURATION
# ==========================================

SEED = 42
EPOCHS = 1000
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 100

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.set_num_threads(4)

device = torch.device("cpu")


def train_model():

    # ======================================
    # 2. LOAD DATA
    # ======================================

    train_df = pd.read_csv(
        "data/processed/train.csv"
    )

    val_df = pd.read_csv(
        "data/processed/validation.csv"
    )

    input_scaler = joblib.load(
        "models/input_scaler.joblib"
    )

    X_train = input_scaler.transform(
        train_df[FEATURES]
    )

    X_val = input_scaler.transform(
        val_df[FEATURES]
    )

    # Standardize both output targets
    target_scaler = StandardScaler()

    y_train = target_scaler.fit_transform(
        train_df[TARGETS]
    )

    y_val = target_scaler.transform(
        val_df[TARGETS]
    )

    joblib.dump(
        target_scaler,
        "models/target_scaler.joblib"
    )

    # ======================================
    # 3. CONVERT DATA TO TENSORS
    # ======================================

    X_train = torch.tensor(
        X_train, dtype=torch.float32
    )

    y_train = torch.tensor(
        y_train, dtype=torch.float32
    )

    X_val = torch.tensor(
        X_val, dtype=torch.float32
    ).to(device)

    y_val = torch.tensor(
        y_val, dtype=torch.float32
    ).to(device)

    train_dataset = TensorDataset(
        X_train, y_train
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    # ======================================
    # 4. INITIALIZE MODEL
    # ======================================

    model = EtchingNN().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=30,
        min_lr=1e-6
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    start_time = time.perf_counter()

    print("\n========================================")
    print("NEURAL NETWORK TRAINING")
    print("========================================")
    print(f"Device: {device}")
    print(f"Maximum epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")

    # ======================================
    # 5. TRAINING LOOP
    # ======================================

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # Forward propagation
            predictions = model(X_batch)

            # Calculate loss
            loss = criterion(
                predictions, y_batch
            )

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            train_loss += (
                loss.item() * len(X_batch)
            )

        train_loss /= len(train_dataset)

        # ==================================
        # 6. VALIDATION
        # ==================================

        model.eval()

        with torch.no_grad():

            val_predictions = model(X_val)

            val_loss = criterion(
                val_predictions, y_val
            ).item()

        scheduler.step(val_loss)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate":
                optimizer.param_groups[0]["lr"]
        })

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch + 1
            patience_counter = 0

        else:

            patience_counter += 1

        if (epoch + 1) % 50 == 0 or epoch == 0:

            print(
                f"Epoch {epoch+1:4d}/{EPOCHS} | "
                f"Train: {train_loss:.8f} | "
                f"Validation: {val_loss:.8f}"
            )

        # Early stopping
        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch "
                f"{epoch+1}"
            )

            break

    training_time = (
        time.perf_counter() - start_time
    )

    # Restore best performing model
    model.load_state_dict(best_state)

    torch.save(
        model.state_dict(),
        "models/etching_nn.pt"
    )

    pd.DataFrame(history).to_csv(
        "results/nn_training_history.csv",
        index=False
    )

    # ======================================
    # 7. GENERATE VALIDATION PREDICTIONS
    # ======================================

    model.eval()

    start = time.perf_counter()

    with torch.no_grad():

        scaled_predictions = model(
            X_val
        ).cpu().numpy()

    prediction_time = (
        time.perf_counter() - start
    )

    # Convert outputs back to physical units
    y_pred = target_scaler.inverse_transform(
        scaled_predictions
    )

    y_actual = val_df[TARGETS].to_numpy()

    metrics = []

    prediction_df = val_df[
        ["simulation_id"] + FEATURES
    ].copy()

    # ======================================
    # 8. EVALUATE BOTH TARGETS
    # ======================================

    for i, target in enumerate(TARGETS):

        actual = y_actual[:, i]
        predicted = y_pred[:, i]

        mae = mean_absolute_error(
            actual, predicted
        )

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(
            actual, predicted
        )

        mape = np.mean(
            np.abs(
                (actual - predicted) / actual
            )
        ) * 100

        metrics.append({
            "target": target,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "MAPE_percent": mape,
            "training_time_s": training_time,
            "prediction_time_s": prediction_time
        })

        prediction_df[
            f"{target}_actual"
        ] = actual

        prediction_df[
            f"{target}_predicted"
        ] = predicted

        prediction_df[
            f"{target}_residual"
        ] = actual - predicted

        print("\n========== MODEL RESULTS ==========")

        print(f"Target: {target}")
        print(f"MAE:    {mae:.6f}")
        print(f"RMSE:   {rmse:.6f}")
        print(f"R2:     {r2:.6f}")
        print(f"MAPE:   {mape:.4f}%")

    # ======================================
    # 9. SAVE RESULTS
    # ======================================

    pd.DataFrame(metrics).to_csv(
        "results/nn_metrics.csv",
        index=False
    )

    prediction_df.to_csv(
        "results/nn_predictions.csv",
        index=False
    )

    print("\n========== TRAINING SUMMARY ==========")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation loss: "
        f"{best_val_loss:.8f}"
    )

    print(
        f"Total training time: "
        f"{training_time:.3f} seconds"
    )

    print(
        f"Batch prediction time: "
        f"{prediction_time:.6f} seconds"
    )

    print("Neural network saved successfully!")


if __name__ == "__main__":

    train_model()
