
"""
Neural Network Preprocessing
Home Credit Default Risk Prediction

Fits preprocessing only on training data.
Keeps transformed feature matrices sparse to reduce memory usage.
Uses float32 to reduce memory consumption.
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way


def create_neural_network_preprocessor(X_train):
    """Create preprocessing pipeline for neural network features."""

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ],
        sparse_threshold=1.0
    )

    return preprocessor


def prepare_neural_network_data():
    """Load, split, and preprocess the dataset."""

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    print("Original dataset shape:", df.shape)

    print("\nApplying feature engineering...")
    df = create_features(df)

    print("\nCreating three-way data split...")

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_three_way(df)

    # Replace infinite values with NaN before imputation.
    X_train = X_train.replace(
        [np.inf, -np.inf], np.nan
    )

    X_val = X_val.replace(
        [np.inf, -np.inf], np.nan
    )

    X_test = X_test.replace(
        [np.inf, -np.inf], np.nan
    )

    print("\nCreating preprocessing pipeline...")

    preprocessor = create_neural_network_preprocessor(
        X_train
    )

    print("\nFitting preprocessing on training data only...")

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    print("Transforming validation data...")
    X_val_processed = preprocessor.transform(X_val)

    print("Transforming test data...")
    X_test_processed = preprocessor.transform(X_test)

    # Convert sparse matrices to float32.
    # This reduces memory usage compared to float64.
    X_train_processed = X_train_processed.astype(
        np.float32
    )

    X_val_processed = X_val_processed.astype(
        np.float32
    )

    X_test_processed = X_test_processed.astype(
        np.float32
    )

    print("\n========== PREPROCESSING RESULTS ==========")

    for name, matrix in [
        ("Training", X_train_processed),
        ("Validation", X_val_processed),
        ("Test", X_test_processed)
    ]:

        print(f"\n{name} set:")
        print("Shape:", matrix.shape)
        print("Data type:", matrix.dtype)
        print("Sparse matrix:", hasattr(matrix, "nnz"))

        if hasattr(matrix, "nnz"):

            print("Non-zero values:", matrix.nnz)

            print(
                "Sparsity:",
                round(
                    100 * (
                        1 - matrix.nnz / (
                            matrix.shape[0] * matrix.shape[1]
                        )
                    ),
                    2
                ),
                "%"
            )

            print(
                "Actual sparse memory:",
                round(
                    (
                        matrix.data.nbytes
                        + matrix.indices.nbytes
                        + matrix.indptr.nbytes
                    ) / (1024 ** 2),
                    2
                ),
                "MB"
            )

        dense_memory_mb = (
            matrix.shape[0] * matrix.shape[1] * 4
            / (1024 ** 2)
        )

        print(
            "Estimated dense float32 memory:",
            round(dense_memory_mb, 2),
            "MB"
        )

    print("\n========== TARGET DISTRIBUTIONS ==========")

    print("\nTraining:")
    print(
        y_train.value_counts(normalize=True)
        .sort_index()
    )

    print("\nValidation:")
    print(
        y_val.value_counts(normalize=True)
        .sort_index()
    )

    print("\nTest:")
    print(
        y_test.value_counts(normalize=True)
        .sort_index()
    )

    print("\nNeural network preprocessing completed!")

    return (
        preprocessor,
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        y_val,
        y_test
    )


if __name__ == "__main__":

    prepare_neural_network_data()
