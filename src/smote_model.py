
"""
SMOTE Model
Home Credit Default Risk Prediction
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_smote_pipeline(X):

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
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ],
        remainder="drop"
    )

    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "smote",
                SMOTE(
                    sampling_strategy=0.5,
                    random_state=42,
                    k_neighbors=3
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    max_iter=500,
                    tol=1e-3,
                    random_state=42
                )
            )
        ]
    )

    return pipeline


def train_smote_model(X_train, y_train):

    model = create_smote_pipeline(X_train)

    model.fit(X_train, y_train)

    return model
