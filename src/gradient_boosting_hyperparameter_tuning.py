
"""
Gradient Boosting Hyperparameter Tuning
Home Credit Default Risk Prediction

Compares different model configurations using
validation ROC-AUC. The independent test set
is not used for tuning.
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

    configurations = [
        {
            "Name": "Baseline",
            "max_iter": 100,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0
        },
        {
            "Name": "More_Estimators",
            "max_iter": 150,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0
        },
        {
            "Name": "Lower_Learning_Rate",
            "max_iter": 150,
            "learning_rate": 0.05,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0
        },
        {
            "Name": "More_Leaves",
            "max_iter": 100,
            "learning_rate": 0.1,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0
        },
        {
            "Name": "Stronger_Regularization",
            "max_iter": 100,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "l2_regularization": 5.0
        }
    ]

    results = []

    for config in configurations:

        print(f"\nTraining configuration: {config['Name']}")

        model = create_gradient_boosting_pipeline(X_train)

        model.set_params(
            classifier__class_weight="balanced",
            classifier__max_iter=config["max_iter"],
            classifier__learning_rate=config["learning_rate"],
            classifier__max_leaf_nodes=config["max_leaf_nodes"],
            classifier__l2_regularization=config["l2_regularization"]
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]

        predictions = (probabilities >= 0.50).astype(int)

        results.append({
            "Configuration": config["Name"],
            "Max_Iter": config["max_iter"],
            "Learning_Rate": config["learning_rate"],
            "Max_Leaf_Nodes": config["max_leaf_nodes"],
            "L2_Regularization": config["l2_regularization"],
            "ROC_AUC": roc_auc_score(y_val, probabilities),
            "F1_Score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC_AUC",
        ascending=False
    )

    results_df.to_csv(
        "reports/gradient_boosting_hyperparameter_tuning.csv",
        index=False
    )

    print("\n========== HYPERPARAMETER RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    best = results_df.iloc[0]

    print("\n========== BEST CONFIGURATION ==========")
    print(f"Configuration: {best['Configuration']}")
    print(f"ROC-AUC: {best['ROC_AUC']:.4f}")
    print(f"F1 Score: {best['F1_Score']:.4f}")
    print(f"Precision: {best['Precision']:.4f}")
    print(f"Recall: {best['Recall']:.4f}")

    print(
        "\nReport saved to "
        "reports/gradient_boosting_hyperparameter_tuning.csv"
    )

    print(
        "\nNote: Configurations are compared using validation data only. "
        "The independent test set is not used."
    )


if __name__ == "__main__":
    main()
