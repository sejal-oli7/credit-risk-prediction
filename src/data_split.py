
"""
Train-Validation Split
Home Credit Default Risk Prediction

Creates reproducible training and validation datasets.
Uses stratification to preserve target class distribution.
"""

import pandas as pd

from sklearn.model_selection import train_test_split


def split_data(
    df: pd.DataFrame,
    target_column: str = "TARGET",
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Separate features and target, then split into train and validation sets.
    """

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in dataset."
        )

    X = df.drop(
        columns=[target_column, "SK_ID_CURR"],
        errors="ignore"
    )

    y = df[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_val, y_train, y_val
