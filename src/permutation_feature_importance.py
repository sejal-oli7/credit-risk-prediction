"""
Permutation Feature Importance
Home Credit Default Risk Prediction

Measures how much validation ROC-AUC decreases
when individual features are randomly shuffled.
"""

import pandas as pd

from sklearn.inspection import permutation_importance

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import (
    create_gradient_boosting_pipeline,
    train_gradient_boosting
)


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

    print("\nTraining Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)

    model.set_params(
        classifier__class_weight="balanced"
    )

    model.fit(X_train, y_train)

    print("\nCalculating permutation importance...")

    importance = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        n_jobs=1
    )

    results = pd.DataFrame({
        "Feature": X_val.columns,
        "Importance_Mean": importance.importances_mean,
        "Importance_Std": importance.importances_std
    })

    results = results.sort_values(
        by="Importance_Mean",
        ascending=False
    )

    results.to_csv(
        "reports/permutation_feature_importance.csv",
        index=False
    )

    print("\n========== TOP 20 FEATURES ==========")

    print(
        results.head(20).round(5).to_string(index=False)
    )

    print("\n========== LOWEST 10 FEATURES ==========")

    print(
        results.tail(10).round(5).to_string(index=False)
    )

    print(
        "\nReport saved to "
        "reports/permutation_feature_importance.csv"
    )

    print(
        "\nNote: Importance is measured using validation ROC-AUC. "
        "Negative values can occur due to sampling variation. "
        "Correlated features can share predictive information. "
        "This analysis does not establish causation. "
        "The independent test set is not used."
    )


if __name__ == "__main__":
    main()