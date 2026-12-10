
"""Compare validation model performance and demographic fairness across thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)
SUBGROUP_PATH = Path(
    "reports/neural_network_subgroup_threshold_metrics.csv"
)
OUTPUT_PATH = Path(
    "reports/neural_network_fairness_performance_tradeoff.csv"
)

THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.654183,
    0.70,
    0.80,
]

GROUP_TYPES = ["Gender", "Age"]
SELECTED_THRESHOLD = 0.654183


def load_and_validate_data():
    """Load validation predictions and subgroup metrics."""

    for path in [PREDICTIONS_PATH, SUBGROUP_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    predictions = pd.read_csv(PREDICTIONS_PATH)
    subgroup = pd.read_csv(SUBGROUP_PATH)

    prediction_columns = {
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    }

    subgroup_columns = {
        "Group_Type",
        "Group",
        "Threshold",
        "Applicant_Count",
        "Selection_Rate",
        "Accuracy",
        "Precision",
        "Recall_TPR",
        "False_Positive_Rate",
        "F1_Score",
    }

    missing_predictions = prediction_columns - set(predictions.columns)
    missing_subgroup = subgroup_columns - set(subgroup.columns)

    if missing_predictions:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing_predictions)}"
        )

    if missing_subgroup:
        raise ValueError(
            f"Missing subgroup columns: {sorted(missing_subgroup)}"
        )

    if predictions[list(prediction_columns)].isna().any().any():
        raise ValueError("Missing values found in prediction data.")

    # F1_Score is not used in the fairness-gap calculations.
    # It may be NaN when both precision and recall are zero.
    required_non_null = subgroup_columns - {"F1_Score"}

    if subgroup[list(required_non_null)].isna().any().any():
        missing = (
            subgroup[list(required_non_null)]
            .isna()
            .sum()
        )
        missing = missing[missing > 0]

        raise ValueError(
            f"Missing values found in subgroup metrics:\n{missing}"
        )

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs found.")

    if not set(predictions["Actual_Default"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected target labels.")

    probabilities = predictions["Predicted_Probability"]

    if not probabilities.between(0, 1).all():
        raise ValueError("Predicted probabilities outside [0, 1].")

    if set(subgroup["Group_Type"].unique()) != set(GROUP_TYPES):
        raise ValueError("Unexpected demographic group types.")

    if not np.allclose(
        sorted(subgroup["Threshold"].unique()),
        THRESHOLDS,
        atol=1e-6,
    ):
        raise ValueError("Unexpected subgroup thresholds.")

    if subgroup.duplicated(
        subset=["Group_Type", "Group", "Threshold"]
    ).any():
        raise ValueError("Duplicate subgroup records found.")

    expected_records = (
        len(THRESHOLDS)
        * subgroup.groupby("Group_Type")["Group"].nunique().sum()
    )

    if len(subgroup) != expected_records:
        raise ValueError(
            f"Expected {expected_records} subgroup records, "
            f"found {len(subgroup)}."
        )

    allowed_f1_missing = int(subgroup["F1_Score"].isna().sum())

    print(
        f"Validation note: {allowed_f1_missing} undefined subgroup "
        "F1 values will be ignored."
    )

    return predictions, subgroup


def calculate_overall_performance(predictions, threshold):
    """Calculate threshold-specific performance on validation predictions."""

    y_true = predictions["Actual_Default"].to_numpy()
    probabilities = predictions["Predicted_Probability"].to_numpy()
    y_pred = (probabilities >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1_Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Average_Precision": average_precision_score(
            y_true, probabilities
        ),
    }


def calculate_fairness_gaps(subgroup_data):
    """Calculate max-minus-min demographic gaps."""

    selection_gap = (
        subgroup_data["Selection_Rate"].max()
        - subgroup_data["Selection_Rate"].min()
    )

    tpr_gap = (
        subgroup_data["Recall_TPR"].max()
        - subgroup_data["Recall_TPR"].min()
    )

    fpr_gap = (
        subgroup_data["False_Positive_Rate"].max()
        - subgroup_data["False_Positive_Rate"].min()
    )

    return {
        "Demographic_Parity_Difference": selection_gap,
        "Equal_Opportunity_Difference": tpr_gap,
        "False_Positive_Rate_Difference": fpr_gap,
        "Equalized_Odds_Difference": max(tpr_gap, fpr_gap),
    }


def main():
    print("=" * 85)
    print("FAIRNESS-PERFORMANCE TRADE-OFF ANALYSIS")
    print("=" * 85)

    predictions, subgroup = load_and_validate_data()

    print("Input validation passed.")
    print(f"Validation predictions: {len(predictions):,}")
    print(f"Subgroup records: {len(subgroup)}")
    print(f"Thresholds: {THRESHOLDS}")

    performance_by_threshold = {
        threshold: calculate_overall_performance(
            predictions, threshold
        )
        for threshold in THRESHOLDS
    }

    results = []

    for group_type in GROUP_TYPES:
        group_data = subgroup[
            subgroup["Group_Type"] == group_type
        ]

        for threshold in THRESHOLDS:
            threshold_groups = group_data[
                np.isclose(group_data["Threshold"], threshold)
            ]

            if threshold_groups.empty:
                raise ValueError(
                    f"No subgroup records for {group_type}, "
                    f"threshold {threshold}."
                )

            fairness = calculate_fairness_gaps(threshold_groups)
            performance = performance_by_threshold[threshold]

            results.append({
                "Group_Type": group_type,
                "Threshold": threshold,
                "Selected_Threshold": (
                    np.isclose(threshold, SELECTED_THRESHOLD)
                ),
                "Applicant_Count": len(predictions),
                **performance,
                **fairness,
            })

    result_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 85)
    print("TRADE-OFF RESULTS")
    print("=" * 85)

    for group_type in GROUP_TYPES:
        print(f"\n{group_type}")

        subset = result_df[
            result_df["Group_Type"] == group_type
        ]

        print(
            subset[
                [
                    "Threshold",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1_Score",
                    "ROC_AUC",
                    "Demographic_Parity_Difference",
                    "Equal_Opportunity_Difference",
                    "False_Positive_Rate_Difference",
                    "Equalized_Odds_Difference",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 85)
    print("ANALYSIS COMPLETED")
    print("=" * 85)
    print(f"Saved report: {OUTPUT_PATH}")
    print(f"Output records: {len(result_df)}")
    print("Independent test set: Not used")


if __name__ == "__main__":
    main()
