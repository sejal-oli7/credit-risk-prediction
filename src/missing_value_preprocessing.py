
"""
Missing Value Preprocessing
Home Credit Default Risk Prediction

Numerical features: Median imputation
Categorical features: Most frequent imputation

The imputer is fitted only on training data to avoid data leakage.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


def create_missing_value_preprocessor(X: pd.DataFrame):
    """Create a missing-value preprocessing transformer."""

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    categorical_imputer = SimpleImputer(
        strategy="most_frequent",
        keep_empty_features=True
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_imputer, numerical_columns),
            ("categorical", categorical_imputer, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


def preprocess_missing_values(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
):
    """Fit imputation on training data and transform both datasets."""

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    preprocessor = create_missing_value_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index
    )

    # Restore numerical column data types after imputation
    for column in numerical_columns:
        X_train_processed[column] = pd.to_numeric(
            X_train_processed[column]
        )

        X_test_processed[column] = pd.to_numeric(
            X_test_processed[column]
        )

    return X_train_processed, X_test_processed, preprocessor
