
"""
Three-Way Data Split
Home Credit Default Risk Prediction

Creates training, validation, and independent test datasets.
Uses stratification to preserve target class distribution.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_engineering import create_features


def split_three_way(
    df: pd.DataFrame,
    target_column: str = "TARGET",
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42
):
    """
    Split data into:
    64% training, 16% validation, and 20% testing.

    validation_size is calculated relative to the remaining
    data after separating the test set.
    """

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError(
            "validation_size must be between 0 and 1."
        )

    X = df.drop(
        columns=[target_column, "SK_ID_CURR"],
        errors="ignore"
    )

    y = df[target_column]

    # First split: 80% development data, 20% test data
    X_development, X_test, y_development, y_test = (
        train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
    )

    # Second split: 80% training, 20% validation
    # of the remaining 80% development data.
    X_train, X_val, y_train, y_val = train_test_split(
        X_development,
        y_development,
        test_size=validation_size,
        random_state=random_state + 1,
        stratify=y_development
    )

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


def print_split_summary(name, X, y):

    print(f"\n{name}")
    print("-" * 40)
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)
    print("Class distribution:")
    print(
        y.value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
        .astype(str)
        .add("%")
    )


if __name__ == "__main__":

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    print("Original dataset shape:", df.shape)

    print("\nApplying feature engineering...")
    df = create_features(df)

    print("\nCreating three-way split...")

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_three_way(df)

    print_split_summary("TRAINING SET", X_train, y_train)
    print_split_summary("VALIDATION SET", X_val, y_val)
    print_split_summary("TEST SET", X_test, y_test)

    total_samples = (
        len(X_train) + len(X_val) + len(X_test)
    )

    print("\n========== SPLIT SUMMARY ==========")

    print(
        f"Training:   {len(X_train):,} "
        f"({len(X_train) / total_samples * 100:.2f}%)"
    )

    print(
        f"Validation: {len(X_val):,} "
        f"({len(X_val) / total_samples * 100:.2f}%)"
    )

    print(
        f"Testing:    {len(X_test):,} "
        f"({len(X_test) / total_samples * 100:.2f}%)"
    )

    print("\nTotal samples:", total_samples)

    assert len(X_train) + len(X_val) + len(X_test) == len(df)

    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)

    print("\nNo overlapping samples detected.")
    print("Three-way data splitting completed successfully!")
