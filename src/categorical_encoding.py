
"""
Categorical Feature Encoding
Home Credit Default Risk Prediction

- OneHotEncoder for categorical features
- Numerical features pass through unchanged
- Unknown categories are handled safely
- Sparse output reduces memory usage
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def create_categorical_encoder(X: pd.DataFrame):
    """Create a transformer for numerical and categorical features."""

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )

    encoder = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_encoder,
                categorical_columns
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
        sparse_threshold=1.0
    )

    return encoder


def encode_categorical_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
):
    """
    Fit encoder on training data and transform train/test datasets.
    """

    encoder = create_categorical_encoder(X_train)

    X_train_encoded = encoder.fit_transform(X_train)
    X_test_encoded = encoder.transform(X_test)

    return X_train_encoded, X_test_encoded, encoder
