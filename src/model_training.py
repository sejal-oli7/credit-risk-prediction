
"""
Logistic Regression Baseline Model
Home Credit Default Risk Prediction
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_logistic_regression_pipeline(X: pd.DataFrame):
    """Create a complete preprocessing and Logistic Regression pipeline."""

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),
            (
                "scaler",
                StandardScaler(with_mean=False)
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ],
        remainder="drop",
        sparse_threshold=1.0
    )

    model = LogisticRegression(
        solver="saga",
        class_weight="balanced",
        max_iter=1000,
        tol=1e-3,
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    return pipeline


def train_logistic_regression(X_train, y_train):
    """Train and return the Logistic Regression pipeline."""

    pipeline = create_logistic_regression_pipeline(X_train)

    pipeline.fit(X_train, y_train)

    return pipeline
