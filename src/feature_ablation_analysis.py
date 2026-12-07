
"""
Feature Ablation Analysis
Home Credit Default Risk Prediction

Evaluates the contribution of engineered feature groups
using validation ROC-AUC and F1 score.
The independent test set is not used.
"""

import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score
)

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import create_gradient_boosting_pipeline


def main():

    print("Loading dataset...")
    df = pd.read_csv("data/raw/application_train.csv")

    print("\nApplying feature engineering...")
    df = create_features(df)

    print("\nCreating three-way split...")

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_three_way(df)

    affordability_features = [
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "GOODS_CREDIT_RATIO",
        "CREDIT_TERM"
    ]

    age_employment_features = [
        "EMPLOYED_TO_AGE_RATIO",
        "REGISTRATION_TO_AGE_RATIO",
        "AGE_YEARS",
        "EMPLOYMENT_YEARS"
    ]

    household_features = [
        "INCOME_PER_FAMILY_MEMBER",
        "CREDIT_PER_FAMILY_MEMBER"
    ]

    all_engineered_features = (
        affordability_features
        + age_employment_features
        + household_features
    )

    experiments = [
        {
            "Name": "Full_Features",
            "Drop": []
        },
        {
            "Name": "Without_Affordability",
            "Drop": affordability_features
        },
        {
            "Name": "Without_Age_Employment",
            "Drop": age_employment_features
        },
        {
            "Name": "Without_Household",
            "Drop": household_features
        },
        {
            "Name": "Without_Engineered_Features",
            "Drop": all_engineered_features
        }
    ]

    results = []

    for experiment in experiments:

        name = experiment["Name"]
        drop_features = experiment["Drop"]

        print(f"\nRunning experiment: {name}")

        X_train_exp = X_train.drop(
            columns=drop_features,
            errors="ignore"
        )

        X_val_exp = X_val.drop(
            columns=drop_features,
            errors="ignore"
        )

        print(f"Remaining features: {X_train_exp.shape[1]}")

        model = create_gradient_boosting_pipeline(
            X_train_exp
        )

        model.set_params(
            classifier__class_weight="balanced"
        )

        model.fit(X_train_exp, y_train)

        probabilities = model.predict_proba(
            X_val_exp
        )[:, 1]

        predictions = (
            probabilities >= 0.50
        ).astype(int)

        results.append({
            "Experiment": name,
            "Removed_Features": len(drop_features),
            "Remaining_Features": X_train_exp.shape[1],
            "ROC_AUC": roc_auc_score(
                y_val, probabilities
            ),
            "F1_Score": f1_score(
                y_val, predictions,
                zero_division=0
            ),
            "Precision": precision_score(
                y_val, predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions,
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC_AUC",
        ascending=False
    )

    results_df.to_csv(
        "reports/feature_ablation_analysis.csv",
        index=False
    )

    print("\n========== FEATURE ABLATION RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n========== BEST EXPERIMENT ==========")

    best = results_df.iloc[0]

    print(f"Experiment: {best['Experiment']}")
    print(f"ROC-AUC: {best['ROC_AUC']:.4f}")
    print(f"F1 Score: {best['F1_Score']:.4f}")

    print(
        "\nReport saved to "
        "reports/feature_ablation_analysis.csv"
    )

    print(
        "\nNote: Experiments use validation data only. "
        "Results indicate predictive contribution, "
        "not causation. The independent test set is not used."
    )


if __name__ == "__main__":
    main()
