
"""
Intersectional Fairness Threshold Sensitivity Analysis

Evaluates fairness metrics across Gender x Age groups at multiple
classification thresholds using validation predictions only.

The independent test set is never accessed.

At the selected threshold, the saved Predicted_Class is reused to
maintain consistency with the existing intersectional fairness report.
At all other thresholds, predictions are recalculated from the
saved predicted probabilities.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

DATA_PATH = Path(
    "data/raw/application_train.csv"
)

ELIGIBILITY_PATH = Path(
    "reports/neural_network_intersectional_fairness_metrics.csv"
)

GROUP_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_group_metrics.csv"
)

GAP_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_fairness_gaps.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_sensitivity_summary.csv"
)

SELECTED_THRESHOLD = 0.654183

THRESHOLDS = sorted(
    set(
        [
            *np.arange(0.30, 0.801, 0.05).round(2).tolist(),
            SELECTED_THRESHOLD,
        ]
    )
)

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

AGE_BINS = [
    0,
    25,
    35,
    45,
    55,
    65,
    np.inf,
]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

ELIGIBLE_GENDERS = ["F", "M"]

ROUNDING_TOLERANCE = 0.0000005


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_inputs(predictions, demographics, eligibility):
    """Validate prediction, demographic, and eligibility data."""

    required_prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    ]

    required_demographic_columns = [
        "SK_ID_CURR",
        "CODE_GENDER",
        "DAYS_BIRTH",
        "TARGET",
    ]

    required_eligibility_columns = [
        "Intersectional_Group",
        "Applicant_Count",
        "Actual_Default_Count",
        "Actual_Non_Default_Count",
        "Eligible_For_Fairness_Comparison",
    ]

    for column in required_prediction_columns:
        if column not in predictions.columns:
            raise ValueError(
                f"Missing prediction column: {column}"
            )

    for column in required_demographic_columns:
        if column not in demographics.columns:
            raise ValueError(
                f"Missing demographic column: {column}"
            )

    for column in required_eligibility_columns:
        if column not in eligibility.columns:
            raise ValueError(
                f"Missing eligibility column: {column}"
            )

    if predictions.empty:
        raise ValueError("Prediction dataset is empty.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate Applicant_ID values found.")

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError("Duplicate SK_ID_CURR values found.")

    if predictions[required_prediction_columns].isna().any().any():
        raise ValueError("Missing values found in prediction data.")

    if demographics[required_demographic_columns].isna().any().any():
        raise ValueError("Missing values found in demographic data.")

    if not set(
        predictions["Actual_Default"].unique()
    ).issubset({0, 1}):
        raise ValueError("Actual_Default must be binary.")

    if not set(
        predictions["Predicted_Class"].unique()
    ).issubset({0, 1}):
        raise ValueError("Predicted_Class must be binary.")

    probabilities = predictions[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities found.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Prediction probabilities must be in [0, 1].")

    if not set(
        demographics["CODE_GENDER"].unique()
    ).issubset({"F", "M", "XNA"}):
        raise ValueError("Unexpected gender category found.")

    if eligibility["Intersectional_Group"].duplicated().any():
        raise ValueError("Duplicate intersectional group definitions.")

    if not set(
        eligibility["Eligible_For_Fairness_Comparison"].unique()
    ).issubset({True, False, 0, 1}):
        raise ValueError("Invalid group eligibility values.")

    print("Input validation passed.")


# ============================================================
# GROUP METRICS
# ============================================================

def calculate_group_metrics(
    gender,
    age_group,
    group_data,
    threshold,
):
    """Calculate classification metrics for one intersectional group."""

    y_true = group_data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    if np.isclose(
        threshold,
        SELECTED_THRESHOLD,
        atol=1e-12,
    ):
        y_pred = group_data[
            "Predicted_Class"
        ].to_numpy(dtype=int)

        prediction_source = "Saved selected-threshold predictions"

    else:
        y_pred = (
            group_data["Predicted_Probability"].to_numpy(dtype=float)
            >= threshold
        ).astype(int)

        prediction_source = "Recalculated from probability"

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    total = len(group_data)

    actual_positive = tp + fn
    actual_negative = tn + fp
    predicted_positive = tp + fp

    accuracy = (
        (tp + tn) / total
        if total > 0
        else np.nan
    )

    tpr = (
        tp / actual_positive
        if actual_positive > 0
        else np.nan
    )

    fpr = (
        fp / actual_negative
        if actual_negative > 0
        else np.nan
    )

    precision = (
        tp / predicted_positive
        if predicted_positive > 0
        else np.nan
    )

    f1_denominator = 2 * tp + fp + fn

    f1_score = (
        2 * tp / f1_denominator
        if f1_denominator > 0
        else np.nan
    )

    selection_rate = predicted_positive / total

    actual_default_rate = actual_positive / total

    return {
        "Threshold": threshold,
        "Gender": gender,
        "Age_Group": age_group,
        "Intersectional_Group": (
            f"{gender}_{age_group.replace(' ', '')}"
        ),
        "Applicant_Count": total,
        "Actual_Default_Count": actual_positive,
        "Actual_Non_Default_Count": actual_negative,
        "Predicted_Default_Count": predicted_positive,
        "Actual_Default_Rate": actual_default_rate,
        "Selection_Rate": selection_rate,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": tpr,
        "True_Positive_Rate": tpr,
        "False_Positive_Rate": fpr,
        "F1_Score": f1_score,
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),
        "Prediction_Source": prediction_source,
    }


# ============================================================
# FAIRNESS GAPS
# ============================================================

def calculate_fairness_gaps(threshold, group_metrics):
    """Calculate fairness gaps across the same eligible groups."""

    if len(group_metrics) != 11:
        raise ValueError(
            "Expected exactly 11 eligible intersectional groups."
        )

    selection = group_metrics["Selection_Rate"]
    tpr = group_metrics["True_Positive_Rate"]
    fpr = group_metrics["False_Positive_Rate"]

    dp_difference = selection.max() - selection.min()

    dp_ratio = (
        selection.min() / selection.max()
        if selection.max() > 0
        else np.nan
    )

    tpr_difference = tpr.max() - tpr.min()

    fpr_difference = fpr.max() - fpr.min()

    equalized_odds_difference = max(
        tpr_difference,
        fpr_difference,
    )

    return {
        "Threshold": threshold,
        "Eligible_Groups": len(group_metrics),
        "Total_Applicants": int(
            group_metrics["Applicant_Count"].sum()
        ),
        "Demographic_Parity_Difference": dp_difference,
        "Demographic_Parity_Ratio": dp_ratio,
        "Equal_Opportunity_Difference": tpr_difference,
        "False_Positive_Rate_Difference": fpr_difference,
        "Equalized_Odds_Difference": equalized_odds_difference,
        "Mean_Group_Accuracy": group_metrics["Accuracy"].mean(),
        "Minimum_Group_Accuracy": group_metrics["Accuracy"].min(),
        "Maximum_Group_Accuracy": group_metrics["Accuracy"].max(),
        "Mean_Group_F1": group_metrics["F1_Score"].mean(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("INTERSECTIONAL FAIRNESS THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 85)

    print("\nThresholds:")
    print(THRESHOLDS)

    print("\nNumber of thresholds:", len(THRESHOLDS))

    print("\nLoading validation predictions...")

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    print("Prediction records:", len(predictions))

    print("\nLoading demographic information...")

    demographics = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    print("\nLoading established group eligibility...")

    eligibility = pd.read_csv(
        ELIGIBILITY_PATH
    )

    validate_inputs(
        predictions,
        demographics,
        eligibility,
    )

    # --------------------------------------------------------
    # MATCH VALIDATION APPLICANTS
    # --------------------------------------------------------

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (results["_merge"] == "both").all():
        raise ValueError(
            "Some validation applicants could not be matched."
        )

    results.drop(
        columns=["_merge"],
        inplace=True,
    )

    if not np.array_equal(
        results["Actual_Default"].to_numpy(),
        results["TARGET"].to_numpy(),
    ):
        raise ValueError(
            "Prediction targets do not match source targets."
        )

    print("Applicant matching and target checks passed.")

    # --------------------------------------------------------
    # VERIFY SELECTED-THRESHOLD CLASS CONSISTENCY
    # --------------------------------------------------------

    recalculated_selected = (
        results["Predicted_Probability"].to_numpy(dtype=float)
        >= SELECTED_THRESHOLD
    ).astype(int)

    saved_selected = results[
        "Predicted_Class"
    ].to_numpy(dtype=int)

    mismatch = recalculated_selected != saved_selected

    boundary_distance = np.abs(
        results["Predicted_Probability"].to_numpy(dtype=float)
        - SELECTED_THRESHOLD
    )

    if (
        mismatch
        & (boundary_distance > ROUNDING_TOLERANCE)
    ).any():
        raise ValueError(
            "Saved classes disagree with selected-threshold "
            "probabilities beyond rounding tolerance."
        )

    print(
        "Selected-threshold consistency passed. "
        "Boundary mismatches:",
        int(mismatch.sum()),
    )

    # --------------------------------------------------------
    # CREATE AGE GROUPS
    # --------------------------------------------------------

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if not (results["Age_Years"] > 0).all():
        raise ValueError("Invalid applicant ages.")

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError("Some applicants have no age group.")

    # --------------------------------------------------------
    # CREATE INTERSECTIONAL GROUPS
    # --------------------------------------------------------

    results = results[
        results["CODE_GENDER"].isin(ELIGIBLE_GENDERS)
    ].copy()

    results["Gender"] = results["CODE_GENDER"]

    results["Age_Group"] = (
        results["Age_Group"].astype(str)
    )

    results["Intersectional_Group"] = (
        results["Gender"]
        + "_"
        + results["Age_Group"].str.replace(" ", "", regex=False)
    )

    # --------------------------------------------------------
    # VERIFY GROUP SUPPORT AGAINST EXISTING REPORT
    # --------------------------------------------------------

    observed_groups = (
        results.groupby(
            "Intersectional_Group",
            observed=True,
        )
        .agg(
            Applicant_Count=("Actual_Default", "size"),
            Actual_Default_Count=("Actual_Default", "sum"),
        )
        .reset_index()
    )

    observed_groups["Actual_Non_Default_Count"] = (
        observed_groups["Applicant_Count"]
        - observed_groups["Actual_Default_Count"]
    )

    comparison = observed_groups.merge(
        eligibility[
            [
                "Intersectional_Group",
                "Applicant_Count",
                "Actual_Default_Count",
                "Actual_Non_Default_Count",
                "Eligible_For_Fairness_Comparison",
            ]
        ],
        on="Intersectional_Group",
        how="outer",
        suffixes=("_observed", "_reference"),
        validate="one_to_one",
        indicator=True,
    )

    if not (comparison["_merge"] == "both").all():
        raise ValueError(
            "Observed groups do not match the existing "
            "intersectional fairness report."
        )

    for column in [
        "Applicant_Count",
        "Actual_Default_Count",
        "Actual_Non_Default_Count",
    ]:
        if not (
            comparison[f"{column}_observed"]
            == comparison[f"{column}_reference"]
        ).all():
            raise ValueError(
                f"Group support mismatch: {column}"
            )

    eligible_groups = eligibility.loc[
        eligibility["Eligible_For_Fairness_Comparison"].astype(bool),
        "Intersectional_Group",
    ].tolist()

    excluded_groups = eligibility.loc[
        ~eligibility["Eligible_For_Fairness_Comparison"].astype(bool),
        "Intersectional_Group",
    ].tolist()

    if len(eligible_groups) != 11:
        raise ValueError(
            f"Expected 11 eligible groups, found {len(eligible_groups)}."
        )

    if excluded_groups != ["M_65+"]:
        raise ValueError(
            f"Unexpected excluded groups: {excluded_groups}"
        )

    print("\nGroup eligibility verified.")
    print("Total groups:", len(eligibility))
    print("Eligible groups:", len(eligible_groups))
    print("Excluded groups:", excluded_groups)

    # --------------------------------------------------------
    # EVALUATE EVERY THRESHOLD
    # --------------------------------------------------------

    group_rows = []
    gap_rows = []

    for threshold in THRESHOLDS:

        print("\n" + "=" * 75)
        print(f"THRESHOLD: {threshold:.6f}")
        print("=" * 75)

        threshold_rows = []

        for group_name in eligible_groups:

            group_data = results[
                results["Intersectional_Group"] == group_name
            ].copy()

            gender = group_data["Gender"].iloc[0]
            age_group = group_data["Age_Group"].iloc[0]

            metrics = calculate_group_metrics(
                gender,
                age_group,
                group_data,
                threshold,
            )

            threshold_rows.append(metrics)

        threshold_df = pd.DataFrame(threshold_rows)

        if len(threshold_df) != 11:
            raise ValueError(
                "Threshold evaluation did not include all 11 groups."
            )

        group_rows.extend(threshold_rows)

        gap_metrics = calculate_fairness_gaps(
            threshold,
            threshold_df,
        )

        gap_rows.append(gap_metrics)

        print("\nFairness gaps:")
        print(
            pd.DataFrame([gap_metrics])
            .round(4)
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # CREATE REPORTS
    # --------------------------------------------------------

    group_report = pd.DataFrame(group_rows)

    gap_report = pd.DataFrame(gap_rows)

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    expected_group_rows = len(THRESHOLDS) * 11

    if len(group_report) != expected_group_rows:
        raise ValueError(
            "Unexpected number of group metric records."
        )

    if len(gap_report) != len(THRESHOLDS):
        raise ValueError(
            "Unexpected number of fairness gap records."
        )

    if group_report.duplicated(
        ["Threshold", "Intersectional_Group"]
    ).any():
        raise ValueError("Duplicate threshold-group records found.")

    if gap_report["Threshold"].duplicated().any():
        raise ValueError("Duplicate threshold records found.")

    allowed_nan_columns = [
        "Precision",
        "F1_Score",
    ]

    for column in group_report.columns:

        if column not in allowed_nan_columns:
            if group_report[column].isna().any():
                raise ValueError(
                    f"Unexpected missing values in {column}."
                )

    if gap_report.isna().any().any():
        raise ValueError(
            "Missing values found in fairness gap report."
        )

    if set(group_report["Threshold"].unique()) != set(THRESHOLDS):
        raise ValueError("Group report threshold mismatch.")

    if set(gap_report["Threshold"].unique()) != set(THRESHOLDS):
        raise ValueError("Gap report threshold mismatch.")

    if not (
        group_report["Intersectional_Group"].nunique() == 11
    ):
        raise ValueError("Unexpected eligible group count.")

    # --------------------------------------------------------
    # CREATE SENSITIVITY SUMMARY
    # --------------------------------------------------------

    summary_report = gap_report[
        [
            "Threshold",
            "Eligible_Groups",
            "Total_Applicants",
            "Demographic_Parity_Difference",
            "Demographic_Parity_Ratio",
            "Equal_Opportunity_Difference",
            "False_Positive_Rate_Difference",
            "Equalized_Odds_Difference",
            "Mean_Group_Accuracy",
            "Minimum_Group_Accuracy",
            "Maximum_Group_Accuracy",
            "Mean_Group_F1",
        ]
    ].copy()

    summary_report["Is_Selected_Threshold"] = np.isclose(
        summary_report["Threshold"],
        SELECTED_THRESHOLD,
        atol=1e-12,
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    group_report.to_csv(
        GROUP_OUTPUT_PATH,
        index=False,
    )

    gap_report.to_csv(
        GAP_OUTPUT_PATH,
        index=False,
    )

    summary_report.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("THRESHOLD SENSITIVITY ANALYSIS COMPLETED")
    print("=" * 85)

    print("\nGroup metrics shape:", group_report.shape)
    print("Fairness gaps shape:", gap_report.shape)
    print("Sensitivity summary shape:", summary_report.shape)

    print("\nFairness sensitivity summary:")
    print(
        summary_report.round(4).to_string(index=False)
    )

    print("\nSaved files:")
    print(GROUP_OUTPUT_PATH)
    print(GAP_OUTPUT_PATH)
    print(SUMMARY_OUTPUT_PATH)

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
