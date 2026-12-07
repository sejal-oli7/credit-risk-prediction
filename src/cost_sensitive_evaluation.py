
"""
Cost-Sensitive Evaluation
Home Credit Default Risk Prediction

Compares hypothetical business costs of false positives
and false negatives using independent test predictions.
"""

import pandas as pd

from sklearn.metrics import confusion_matrix

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import create_gradient_boosting_pipeline


def calculate_cost(y_true, y_pred, fp_cost, fn_cost):

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred
    ).ravel()

    total_cost = (
        fp * fp_cost +
        fn * fn_cost
    )

    return {
        "FP_Cost": fp_cost,
        "FN_Cost": fn_cost,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,
        "Total_Cost": total_cost
    }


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

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)
    model.set_params(classifier__class_weight="balanced")
    model.fit(X_train, y_train)

    print("\nGenerating test predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    # Hypothetical relative cost scenarios.
    scenarios = [
        {"Scenario": "Equal Cost", "FP": 1, "FN": 1},
        {"Scenario": "FN More Expensive", "FP": 1, "FN": 3},
        {"Scenario": "FN Much More Expensive", "FP": 1, "FN": 5},
        {"Scenario": "FP More Expensive", "FP": 3, "FN": 1},
    ]

    results = []

    for scenario in scenarios:

        result = calculate_cost(
            y_test,
            predictions,
            scenario["FP"],
            scenario["FN"]
        )

        result["Scenario"] = scenario["Scenario"]
        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "Scenario",
            "FP_Cost",
            "FN_Cost",
            "True_Negatives",
            "False_Positives",
            "False_Negatives",
            "True_Positives",
            "Total_Cost"
        ]
    ]

    results_df.to_csv(
        "reports/cost_sensitive_evaluation.csv",
        index=False
    )

    print("\n========== COST-SENSITIVE RESULTS ==========")
    print(results_df.to_string(index=False))

    print(
        "\nReport saved to "
        "reports/cost_sensitive_evaluation.csv"
    )

    print(
        "\nNote: Costs are hypothetical relative units, "
        "not actual financial losses."
    )


if __name__ == "__main__":
    main()
