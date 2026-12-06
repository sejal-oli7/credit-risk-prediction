
"""
SHAP Model Explainability
Home Credit Default Risk Prediction
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


def run_shap_analysis():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    X_train, X_val, y_train, y_val = split_data(df)

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)
    model.set_params(classifier__class_weight="balanced")

    model.fit(X_train, y_train)

    feature_names = list(X_train.columns)

    # Identify categorical and numerical columns
    categorical_columns = [
        col for col in feature_names
        if not pd.api.types.is_numeric_dtype(X_train[col])
    ]

    numerical_columns = [
        col for col in feature_names
        if col not in categorical_columns
    ]

    print("\nCategorical features:", len(categorical_columns))
    print("Numerical features:", len(numerical_columns))

    # Create temporary numeric representations for SHAP
    encoded_train = pd.DataFrame(index=X_train.index)
    encoded_val = pd.DataFrame(index=X_val.index)

    category_maps = {}

    for col in numerical_columns:

        encoded_train[col] = pd.to_numeric(
            X_train[col],
            errors="coerce"
        ).astype(float)

        encoded_val[col] = pd.to_numeric(
            X_val[col],
            errors="coerce"
        ).astype(float)

    for col in categorical_columns:

        categories = list(X_train[col].dropna().unique())

        category_maps[col] = categories

        mapping = {
            category: index
            for index, category in enumerate(categories)
        }

        encoded_train[col] = (
            X_train[col].map(mapping).fillna(-1).astype(float)
        )

        encoded_val[col] = (
            X_val[col].map(mapping).fillna(-1).astype(float)
        )

    # Keep original feature order
    encoded_train = encoded_train[feature_names]
    encoded_val = encoded_val[feature_names]

    # Small samples to control memory and execution time
    background = encoded_train.sample(
        n=min(5, len(encoded_train)),
        random_state=42
    )

    explain_data = encoded_val.sample(
        n=min(10, len(encoded_val)),
        random_state=42
    )

    print("\nBackground samples:", len(background))
    print("Applicants to explain:", len(explain_data))
    print("Input features:", len(feature_names))

    # Convert SHAP's numeric input back to original model input
    def predict_default_probability(data):

        if isinstance(data, pd.DataFrame):
            numeric_data = data.copy()
        else:
            numeric_data = pd.DataFrame(
                data,
                columns=feature_names
            )

        original_data = pd.DataFrame(
            index=numeric_data.index
        )

        for col in numerical_columns:

            original_data[col] = numeric_data[col].values

        for col in categorical_columns:

            categories = category_maps[col]

            def decode(value):

                if not np.isfinite(value):
                    return np.nan

                index = int(round(value))

                if 0 <= index < len(categories):
                    return categories[index]

                return np.nan

            original_data[col] = (
                numeric_data[col].map(decode)
            )

        original_data = original_data[feature_names]

        return model.predict_proba(original_data)[:, 1]

    print("\nCreating Permutation SHAP explainer...")

    explainer = shap.PermutationExplainer(
        predict_default_probability,
        background,
        feature_names=feature_names
    )

    max_evals = 2 * len(feature_names) + 1

    print("\nCalculating SHAP values...")
    print("Maximum evaluations per applicant:", max_evals)

    shap_values = explainer(
        explain_data,
        max_evals=max_evals
    )

    print("\nCalculating feature importance...")

    mean_absolute_shap = np.abs(
        shap_values.values
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": mean_absolute_shap
    })

    importance_df = importance_df.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    Path("reports").mkdir(exist_ok=True)

    importance_df.to_csv(
        "reports/shap_feature_importance.csv",
        index=False
    )

    print("\n========== TOP 20 SHAP FEATURES ==========")

    print(
        importance_df.head(20).to_string(index=False)
    )

    print("\nGenerating SHAP visualization...")

    shap.plots.bar(
        shap_values,
        max_display=20,
        show=False
    )

    plt.title("Top 20 Features - SHAP Explainability")
    plt.tight_layout()

    plt.savefig(
        "reports/shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP analysis completed successfully.")

    print("CSV: reports/shap_feature_importance.csv")
    print("Plot: reports/shap_feature_importance.png")


if __name__ == "__main__":
    run_shap_analysis()
