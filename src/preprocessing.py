
"""
Prepare semiconductor etching data for
machine learning surrogate models.
"""

from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "pressure_mTorr",
    "power_W",
    "temperature_C",
    "flow_sccm"
]

TARGETS = [
    "mean_rate",
    "non_uniformity"
]

RANDOM_SEED = 42


def prepare_data():

    # Load simulation dataset
    df = pd.read_csv(
        "data/raw/etching_dataset.csv"
    )

    # 70% training, 30% temporary
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED
    )

    # Split remaining data equally
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED
    )

    # Verify independent subsets
    train_ids = set(train_df["simulation_id"])
    val_ids = set(val_df["simulation_id"])
    test_ids = set(test_df["simulation_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Fit scaler on training data only
    scaler = StandardScaler()

    scaler.fit(train_df[FEATURES])

    # Create directories
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save data partitions
    train_df.to_csv(
        output_dir / "train.csv",
        index=False
    )

    val_df.to_csv(
        output_dir / "validation.csv",
        index=False
    )

    test_df.to_csv(
        output_dir / "test.csv",
        index=False
    )

    # Save fitted scaler
    joblib.dump(
        scaler,
        model_dir / "input_scaler.joblib"
    )

    print("\n========== DATA PREPROCESSING ==========")

    print(f"Total samples:      {len(df)}")
    print(f"Training samples:   {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Testing samples:    {len(test_df)}")

    print("\nFeatures:")
    print(FEATURES)

    print("\nTargets:")
    print(TARGETS)

    print("\nNo data leakage between subsets!")
    print("Input scaler saved successfully!")
    print("Data preprocessing completed!")


if __name__ == "__main__":
    prepare_data()
