
"""
Neural Network Subgroup Threshold Sensitivity Analysis
Home Credit Default Risk Prediction

Evaluates how common classification thresholds affect
gender and age subgroup performance.

Uses validation predictions only.
The independent test set is not used.
"""

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PREDICTIONS_PATH = (
    "reports/neural_network_individual_predictions.csv"
)

DATA_PATH = "data/raw/application_train.csv"

GROUP_OUTPUT_PATH = (
    "reports/neural_network_subgroup_threshold_metrics.csv"
)

SUMMARY_OUTPUT_PATH = (
    "reports/neural_network_subgroup_threshold_gaps.csv"
)

THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.654183,
    0.70,
    0.80
]

SELECTED_THRESHOLD = 0.654183

MIN_GROUP_SIZE = 100

AGE_BINS = [
    0, 25, 35, 45, 55, 65, np.inf
]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+"
]


# --------------------------------------------------
# SUBGROUP METRICS
# --------------------------------------------------

def calculate_metrics(
    group_type,
    group_name,
    group_data,
    threshold
):

    y_true = group_data["Actual_Default"].to_numpy()

    probabilities = (
        group_data["Predicted_Probability"].to_numpy()
    )

    # Recalculate predictions for the current threshold.
    y_pred = (probabilities >= threshold).astype(int)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    total = len(group_data)

    actual_positive = tp + fn
    actual_negative = tn + fp

    accuracy = (
        (tp + tn) / total
        if total > 0 else np.nan
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else np.nan
    )

    recall = (
        tp / actual_positive
        if actual_positive > 0 else np.nan
    )

    specificity = (
        tn / actual_negative
        if actual_negative > 0 else np.nan
    )

    fpr = (
        fp / actual_negative
        if actual_negative > 0 else np.nan
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (
            not np.isnan(precision)
            and not np.isnan(recall)
            and (precision + recall) > 0
        )
        else np.nan
    )

    selection_rate = (
        (tp + fp) / total
        if total > 0 else np.nan
    )

    actual_default_rate = (
        actual_positive / total
        if total > 0 else np.nan
    )

    return {
        "Group_Type": group_type,
        "Group": group_name,
        "Threshold": threshold,

        "Applicant_Count": total,
        "Actual_Default_Count": actual_positive,
        "Actual_Default_Rate": actual_default_rate,

        "Predicted_Default_Count": tp + fp,
        "Selection_Rate": selection_rate,

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall_TPR": recall,
        "Specificity": specificity,
        "False_Positive_Rate": fpr,
        "F1_Score": f1,

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# --------------------------------------------------
# GAP CALCULATIONS
# --------------------------------------------------

def calculate_threshold_gaps(
    group_type,
    threshold,
    group_metrics
):

    selection_rates = (
        group_metrics["Selection_Rate"].dropna()
    )

    tpr_values = (
        group_metrics["Recall_TPR"].dropna()
    )

    fpr_values = (
        group_metrics["False_Positive_Rate"].dropna()
    )

    dp_difference = (
        selection_rates.max() - selection_rates.min()
        if len(selection_rates) >= 2 else np.nan
    )

    dp_ratio = (
        selection_rates.min() / selection_rates.max()
        if (
            len(selection_rates) >= 2
            and selection_rates.max() > 0
        )
        else np.nan
    )

    tpr_difference = (
        tpr_values.max() - tpr_values.min()
        if len(tpr_values) >= 2 else np.nan
    )

    fpr_difference = (
        fpr_values.max() - fpr_values.min()
        if len(fpr_values) >= 2 else np.nan
    )

    equalized_odds_difference = (
        max(tpr_difference, fpr_difference)
        if (
            not np.isnan(tpr_difference)
            and not np.isnan(fpr_difference)
        )
        else np.nan
    )

    return {
        "Group_Type": group_type,
        "Threshold": threshold,
        "Number_Of_Groups": len(group_metrics),

        "Demographic_Parity_Difference": dp_difference,
        "Demographic_Parity_Ratio": dp_ratio,

        "Equal_Opportunity_Difference": tpr_difference,
        "False_Positive_Rate_Difference": fpr_difference,

        "Equalized_Odds_Difference": (
            equalized_odds_difference
        )
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 75)
    print("NEURAL NETWORK SUBGROUP THRESHOLD SENSITIVITY")
    print("=" * 75)

    # ----------------------------------------------
    # LOAD VALIDATION PREDICTIONS
    # ----------------------------------------------

    print("\nLoading individual validation predictions...")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    print("Prediction records:", len(predictions))

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability"
    ]

    assert all(
        column in predictions.columns
        for column in required_columns
    )

    assert predictions["Applicant_ID"].is_unique

    assert predictions["Predicted_Probability"].notna().all()

    assert predictions["Actual_Default"].isin([0, 1]).all()

    assert predictions[
        "Predicted_Probability"
    ].between(0, 1).all()

    # ----------------------------------------------
    # LOAD DEMOGRAPHIC DATA
    # ----------------------------------------------

    print("\nLoading demographic information...")

    demographic_data = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET"
        ]
    )

    results = predictions.merge(
        demographic_data,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one"
    )

    assert len(results) == len(predictions)

    assert results["CODE_GENDER"].notna().all()

    assert results["DAYS_BIRTH"].notna().all()

    assert results["TARGET"].notna().all()

    assert (
        results["Actual_Default"].to_numpy()
        == results["TARGET"].to_numpy()
    ).all(), "Target mismatch detected!"

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False
    )

    assert results["Age_Group"].notna().all()

    print("Applicant matching successful.")

    print("\nThresholds:", THRESHOLDS)

    print("Selected threshold:", SELECTED_THRESHOLD)

    # ----------------------------------------------
    # DEFINE SUBGROUPS
    # ----------------------------------------------

    subgroup_definitions = []

    gender_results = results[
        results["CODE_GENDER"].isin(["F", "M"])
    ]

    for gender in ["F", "M"]:

        group_data = gender_results[
            gender_results["CODE_GENDER"] == gender
        ]

        if len(group_data) >= MIN_GROUP_SIZE:

            subgroup_definitions.append(
                ("Gender", gender, group_data)
            )

    for age_group in AGE_LABELS:

        group_data = results[
            results["Age_Group"] == age_group
        ]

        if len(group_data) >= MIN_GROUP_SIZE:

            subgroup_definitions.append(
                ("Age", age_group, group_data)
            )

    assert len(subgroup_definitions) >= 2

    # ----------------------------------------------
    # EVALUATE ALL THRESHOLDS
    # ----------------------------------------------

    group_rows = []
    summary_rows = []

    for threshold in THRESHOLDS:

        print("\n" + "=" * 65)
        print(f"THRESHOLD: {threshold:.6f}")
        print("=" * 65)

        threshold_metrics = []

        for group_type, group_name, group_data in (
            subgroup_definitions
        ):

            metrics = calculate_metrics(
                group_type,
                group_name,
                group_data,
                threshold
            )

            group_rows.append(metrics)
            threshold_metrics.append(metrics)

        threshold_df = pd.DataFrame(threshold_metrics)

        for group_type in ["Gender", "Age"]:

            group_subset = threshold_df[
                threshold_df["Group_Type"] == group_type
            ]

            if len(group_subset) < 2:
                continue

            gap_metrics = calculate_threshold_gaps(
                group_type,
                threshold,
                group_subset
            )

            summary_rows.append(gap_metrics)

            print(f"\n{group_type} subgroup metrics:")

            print(
                group_subset[
                    [
                        "Group",
                        "Applicant_Count",
                        "Accuracy",
                        "Precision",
                        "Recall_TPR",
                        "False_Positive_Rate",
                        "F1_Score"
                    ]
                ].round(4).to_string(index=False)
            )

            print(f"\n{group_type} fairness gaps:")

            print(
                pd.DataFrame([gap_metrics])
                .round(4)
                .to_string(index=False)
            )

    # ----------------------------------------------
    # CREATE REPORT DATAFRAMES
    # ----------------------------------------------

    group_report = pd.DataFrame(group_rows)

    summary_report = pd.DataFrame(summary_rows)

    if group_report.empty or summary_report.empty:

        raise ValueError(
            "Threshold sensitivity analysis produced no results."
        )

    # ----------------------------------------------
    # VALIDATION
    # ----------------------------------------------

    expected_group_count = len(subgroup_definitions)

    expected_group_rows = (
        expected_group_count * len(THRESHOLDS)
    )

    assert len(group_report) == expected_group_rows

    # Precision and F1 can be undefined when a subgroup
    # has no predicted positive applicants.
    #
    # NaN is allowed ONLY in these two metric columns.
    # All other columns must contain valid values.

    allowed_nan_columns = [
        "Precision",
        "F1_Score"
    ]

    for column in group_report.columns:

        if column not in allowed_nan_columns:

            assert group_report[column].notna().all(), (
                f"Unexpected missing values in {column}"
            )

    # Validate that undefined precision occurs only
    # when there are no predicted positive applicants.

    no_predicted_positives = (
        group_report["Predicted_Default_Count"] == 0
    )

    assert group_report.loc[
        no_predicted_positives,
        "Precision"
    ].isna().all()

    # Gap report must not contain missing values.

    assert summary_report.notna().all().all(), (
        "Unexpected missing values in fairness gap report"
    )

    assert set(group_report["Threshold"].unique()) == set(
        THRESHOLDS
    )

    assert set(summary_report["Threshold"].unique()) == set(
        THRESHOLDS
    )

    # ----------------------------------------------
    # SAVE REPORTS
    # ----------------------------------------------

    group_report.to_csv(
        GROUP_OUTPUT_PATH,
        index=False
    )

    summary_report.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False
    )

    # ----------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL THRESHOLD SENSITIVITY SUMMARY")
    print("=" * 75)

    print("\nGroup report shape:", group_report.shape)

    print("Gap report shape:", summary_report.shape)

    print("\nMissing values in group report:")

    print(group_report.isna().sum())

    print("\nMissing values in gap report:")

    print(summary_report.isna().sum())

    print("\nSaved:", GROUP_OUTPUT_PATH)

    print("Saved:", SUMMARY_OUTPUT_PATH)

    print("\nThreshold sensitivity analysis completed!")


if __name__ == "__main__":
    main()
