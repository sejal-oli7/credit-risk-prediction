
"""Perform intersectional calibration and reliability analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

RAW_DATA_PATH = Path(
    "data/raw/application_train.csv"
)

CALIBRATION_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration.csv"
)

RELIABILITY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_reliability.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_audit.csv"
)

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20
NUMBER_OF_BINS = 10

GENDER_ORDER = ["F", "M"]
AGE_GROUP_ORDER = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]


def load_validation_data():
    """Load saved validation predictions and validation demographics."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_PATH}"
        )

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    ]

    missing_columns = [
        column
        for column in required_prediction_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing prediction columns: {missing_columns}"
        )

    if predictions.empty:
        raise ValueError("Validation predictions are empty.")

    if predictions["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs in predictions.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs in predictions.")

    predictions["Actual_Default"] = pd.to_numeric(
        predictions["Actual_Default"],
        errors="raise",
    )

    predictions["Predicted_Probability"] = pd.to_numeric(
        predictions["Predicted_Probability"],
        errors="raise",
    )

    predictions["Predicted_Class"] = pd.to_numeric(
        predictions["Predicted_Class"],
        errors="raise",
    )

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Actual labels must contain only 0 and 1.")

    if not predictions["Predicted_Class"].isin([0, 1]).all():
        raise ValueError("Predicted classes must contain only 0 and 1.")

    probabilities = predictions["Predicted_Probability"]

    if not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities contain non-finite values.")

    if not probabilities.between(0, 1).all():
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    # Read demographic columns only.
    # TARGET is intentionally excluded to avoid reading labels
    # from applicants outside the validation prediction set.
    demographics = pd.read_csv(
        RAW_DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
        ],
    )

    demographics = demographics[
        demographics["SK_ID_CURR"].isin(
            predictions["Applicant_ID"]
        )
    ].copy()

    if demographics.empty:
        raise ValueError(
            "No matching validation applicants found in demographics."
        )

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs found in demographics."
        )

    if demographics[
        ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH"]
    ].isna().any().any():
        raise ValueError("Missing demographic values.")

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not results["_merge"].eq("both").all():
        raise ValueError(
            "Some validation applicants have no demographic match."
        )

    results.drop(
        columns=["SK_ID_CURR", "_merge"],
        inplace=True,
    )

    if len(results) != len(predictions):
        raise ValueError(
            "Applicant count changed after demographic merging."
        )

    # Convert age from days to years.
    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if (results["Age_Years"] <= 0).any():
        raise ValueError("Invalid age values detected.")

    age_bins = [
        0,
        25,
        35,
        45,
        55,
        65,
        np.inf,
    ]

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=age_bins,
        labels=AGE_GROUP_ORDER,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError(
            "Some applicants could not be assigned an age group."
        )

    results["CODE_GENDER"] = (
        results["CODE_GENDER"].astype(str)
    )

    results["Intersectional_Group"] = (
        results["CODE_GENDER"]
        + "_"
        + results["Age_Group"].astype(str).str.replace(
            " ",
            "",
            regex=False,
        )
    )

    return results


def calculate_reliability_metrics(group):
    """Calculate calibration metrics for one applicant group."""

    actual = group["Actual_Default"].to_numpy(dtype=int)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    brier_score = brier_score_loss(
        actual,
        probability,
    )

    mean_predicted_probability = float(
        np.mean(probability)
    )

    observed_default_rate = float(
        np.mean(actual)
    )

    calibration_gap = (
        mean_predicted_probability
        - observed_default_rate
    )

    bin_edges = np.linspace(
        0,
        1,
        NUMBER_OF_BINS + 1,
    )

    # The final bin includes probability 1.0.
    bin_indices = np.digitize(
        probability,
        bin_edges[1:-1],
        right=False,
    )

    reliability_rows = []

    absolute_bin_errors = []
    bin_weights = []

    for bin_index in range(NUMBER_OF_BINS):

        mask = bin_indices == bin_index

        bin_actual = actual[mask]
        bin_probability = probability[mask]

        bin_count = len(bin_actual)

        if bin_count == 0:
            mean_bin_probability = np.nan
            observed_bin_rate = np.nan
            bin_calibration_gap = np.nan
        else:
            mean_bin_probability = float(
                np.mean(bin_probability)
            )

            observed_bin_rate = float(
                np.mean(bin_actual)
            )

            bin_calibration_gap = (
                mean_bin_probability
                - observed_bin_rate
            )

            absolute_bin_errors.append(
                abs(bin_calibration_gap)
            )

            bin_weights.append(
                bin_count / len(group)
            )

        reliability_rows.append(
            {
                "Probability_Bin": (
                    f"{bin_edges[bin_index]:.1f}"
                    f"-{bin_edges[bin_index + 1]:.1f}"
                ),
                "Bin_Lower_Bound": bin_edges[bin_index],
                "Bin_Upper_Bound": bin_edges[bin_index + 1],
                "Applicant_Count": bin_count,
                "Mean_Predicted_Probability": (
                    mean_bin_probability
                ),
                "Observed_Default_Rate": observed_bin_rate,
                "Calibration_Gap": bin_calibration_gap,
                "Absolute_Calibration_Gap": (
                    abs(bin_calibration_gap)
                    if bin_count > 0
                    else np.nan
                ),
            }
        )

    expected_calibration_error = float(
        np.sum(
            np.array(bin_weights)
            * np.array(absolute_bin_errors)
        )
    )

    maximum_calibration_error = float(
        np.max(absolute_bin_errors)
    )

    metrics = {
        "Applicant_Count": len(group),
        "Actual_Default_Support": int(actual.sum()),
        "Actual_Non_Default_Support": int(
            len(actual) - actual.sum()
        ),
        "Brier_Score": float(brier_score),
        "Mean_Predicted_Probability": (
            mean_predicted_probability
        ),
        "Observed_Default_Rate": observed_default_rate,
        "Calibration_Gap": float(calibration_gap),
        "Absolute_Calibration_Gap": float(
            abs(calibration_gap)
        ),
        "Expected_Calibration_Error": (
            expected_calibration_error
        ),
        "Maximum_Calibration_Error": (
            maximum_calibration_error
        ),
        "Non_Empty_Bins": len(absolute_bin_errors),
    }

    return metrics, reliability_rows


def create_intersectional_groups(results):
    """Create Gender x Age groups and apply support eligibility rules."""

    audit_rows = []

    gender_counts = results["CODE_GENDER"].value_counts()

    for gender in ["F", "M", "XNA"]:
        audit_rows.append(
            {
                "Group_Type": "Gender",
                "Group": gender,
                "Applicant_Count": int(
                    gender_counts.get(gender, 0)
                ),
            }
        )

    intersectional_groups = []

    for gender in GENDER_ORDER:
        for age_group in AGE_GROUP_ORDER:

            group_name = (
                f"{gender}_"
                + age_group.replace(" ", "")
            )

            group = results[
                (results["CODE_GENDER"] == gender)
                & (results["Age_Group"] == age_group)
            ].copy()

            applicant_count = len(group)

            default_support = int(
                group["Actual_Default"].sum()
            )

            non_default_support = (
                applicant_count - default_support
            )

            eligible = (
                applicant_count >= MIN_GROUP_SIZE
                and default_support >= MIN_CLASS_SUPPORT
                and non_default_support >= MIN_CLASS_SUPPORT
            )

            if applicant_count < MIN_GROUP_SIZE:
                exclusion_reason = "Below minimum group size"
            elif default_support < MIN_CLASS_SUPPORT:
                exclusion_reason = "Insufficient default support"
            elif non_default_support < MIN_CLASS_SUPPORT:
                exclusion_reason = (
                    "Insufficient non-default support"
                )
            else:
                exclusion_reason = "Eligible"

            audit_rows.append(
                {
                    "Group_Type": "Gender x Age",
                    "Group": group_name,
                    "Applicant_Count": applicant_count,
                    "Actual_Default_Support": default_support,
                    "Actual_Non_Default_Support": (
                        non_default_support
                    ),
                    "Eligible_For_Calibration": eligible,
                    "Exclusion_Reason": exclusion_reason,
                }
            )

            if eligible:
                intersectional_groups.append(
                    (group_name, group)
                )

    return intersectional_groups, audit_rows


def main():
    """Run validation-only intersectional calibration analysis."""

    print("=" * 70)
    print("INTERSECTIONAL CALIBRATION AND RELIABILITY ANALYSIS")
    print("=" * 70)

    results = load_validation_data()

    print(
        f"\nValidation applicants loaded: {len(results):,}"
    )

    print(
        "Independent test predictions are not accessed."
    )

    intersectional_groups, audit_rows = (
        create_intersectional_groups(results)
    )

    calibration_rows = []
    reliability_rows = []

    for group_name, group in intersectional_groups:

        metrics, group_reliability = (
            calculate_reliability_metrics(group)
        )

        metrics["Intersectional_Group"] = group_name

        calibration_rows.append(metrics)

        for row in group_reliability:
            row["Intersectional_Group"] = group_name
            reliability_rows.append(row)

    if not calibration_rows:
        raise ValueError(
            "No eligible intersectional groups found."
        )

    calibration_df = pd.DataFrame(
        calibration_rows
    )

    reliability_df = pd.DataFrame(
        reliability_rows
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    # Overall validation population metrics.
    overall_metrics, overall_reliability = (
        calculate_reliability_metrics(results)
    )

    overall_metrics["Intersectional_Group"] = "Overall"

    overall_row = pd.DataFrame(
        [overall_metrics]
    )

    calibration_df = pd.concat(
        [overall_row, calibration_df],
        ignore_index=True,
    )

    overall_reliability_df = pd.DataFrame(
        overall_reliability
    )

    overall_reliability_df[
        "Intersectional_Group"
    ] = "Overall"

    reliability_df = pd.concat(
        [
            overall_reliability_df,
            reliability_df,
        ],
        ignore_index=True,
    )

    # Audit information.
    audit_df = pd.concat(
        [
            audit_df,
            pd.DataFrame(
                [
                    {
                        "Group_Type": "Population",
                        "Group": "Validation",
                        "Applicant_Count": len(results),
                        "Eligible_For_Calibration": True,
                    },
                    {
                        "Group_Type": "Population",
                        "Group": "Eligible Intersectional Groups",
                        "Applicant_Count": int(
                            calibration_df[
                                calibration_df[
                                    "Intersectional_Group"
                                ] != "Overall"
                            ]["Applicant_Count"].sum()
                        ),
                        "Eligible_For_Calibration": True,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )

    # Validate output dimensions.
    expected_calibration_rows = (
        len(intersectional_groups) + 1
    )

    if len(calibration_df) != expected_calibration_rows:
        raise ValueError(
            "Unexpected calibration report row count."
        )

    expected_reliability_rows = (
        expected_calibration_rows * NUMBER_OF_BINS
    )

    if len(reliability_df) != expected_reliability_rows:
        raise ValueError(
            "Unexpected reliability report row count."
        )

    if not np.isfinite(
        calibration_df[
            [
                "Brier_Score",
                "Mean_Predicted_Probability",
                "Observed_Default_Rate",
                "Calibration_Gap",
                "Expected_Calibration_Error",
                "Maximum_Calibration_Error",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite calibration metrics detected."
        )

    metric_columns = [
        "Brier_Score",
        "Mean_Predicted_Probability",
        "Observed_Default_Rate",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
    ]

    for column in metric_columns:
        if not calibration_df[column].between(0, 1).all():
            raise ValueError(
                f"Calibration metric outside [0, 1]: {column}"
            )

    # Ensure each eligible group has exactly ten reliability bins.
    bin_counts = reliability_df.groupby(
        "Intersectional_Group"
    ).size()

    if not bin_counts.eq(NUMBER_OF_BINS).all():
        raise ValueError(
            "Reliability bin count validation failed."
        )

    # Save reports.
    CALIBRATION_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    calibration_df.to_csv(
        CALIBRATION_OUTPUT_PATH,
        index=False,
    )

    reliability_df.to_csv(
        RELIABILITY_OUTPUT_PATH,
        index=False,
    )

    audit_df.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\nCalibration report:")
    print(calibration_df.to_string(index=False))

    print("\nReport dimensions:")
    print(
        "Calibration:",
        calibration_df.shape,
    )
    print(
        "Reliability:",
        reliability_df.shape,
    )
    print(
        "Audit:",
        audit_df.shape,
    )

    print("\nSaved reports:")
    print(CALIBRATION_OUTPUT_PATH)
    print(RELIABILITY_OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
