
"""
SMOTENC Model
Home Credit Default Risk Prediction
"""

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler
)


def create_smotenc_pipeline(X):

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
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                )
            )
        ]
    )

    # First preprocessing:
    # Numerical features are scaled.
    # Categorical features are temporarily ordinal encoded.

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ],
        remainder="drop",
        sparse_threshold=0
    )

    # Identify categorical feature positions for SMOTENC.

    categorical_indices = list(
        range(
            len(numerical_columns),
            len(numerical_columns) + len(categorical_columns)
        )
    )

    # Convert categorical features into one-hot features
    # after SMOTENC generates synthetic samples.

    encoder = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                list(range(len(numerical_columns)))
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_indices
            )
        ],
        remainder="drop"
    )

    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "smotenc",
                SMOTENC(
                    categorical_features=categorical_indices,
                    sampling_strategy=0.5,
                    random_state=42,
                    k_neighbors=3
                )
            ),
            ("encoder", encoder),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    max_iter=200,
                    tol=0.01,
                    random_state=42
                )
            )
        ]
    )

    return pipeline


def train_smotenc_model(X_train, y_train):

    model = create_smotenc_pipeline(X_train)

    model.fit(X_train, y_train)

    return model
