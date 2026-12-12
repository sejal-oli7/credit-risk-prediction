
"""Analyze prediction confidence and high-confidence errors across
Gender x Age groups using validation predictions only.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

DATASET_PATH = Path(
    "data/raw/application_train.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_prediction_confidence.csv"
)

AUDIT_PATH = Path(
    "reports/neural_network_intersectional_prediction_confidence_audit.csv"
)

HIGH_CONFIDENCE_THRESHOLDS = (0.80, 0.90, 0.95)

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

GENDER_LABELS = ["F", "M"]


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    """Load validation predictions and matching demographics."""

    predictions = pd.read_csv(PREDICTIONS_PATH)

    demographics = pd.read_csv(
        DATASET_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    required_columns = {
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
        "Prediction_Result",
    }

    if not required_columns.issubset(predictions.columns):
        raise ValueError("Required prediction columns are missing.")

    if predictions.empty:
        raise ValueError("Predictions are empty.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs in predictions.")

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError("Duplicate applicant IDs in demographics.")

    if predictions[list(required_columns)].isna().any().any():
        raise ValueError("Missing values in prediction data.")

    if demographics[
        ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "TARGET"]
    ].isna().any().any():
        raise ValueError("Missing demographic values.")

    if not set(predictions["Actual_Default"].unique()).issubset({0, 1}):
        raise ValueError("Actual targets must be binary.")

    if not set(predictions["Predicted_Class"].unique()).issubset({0, 1}):
        raise ValueError("Predicted classes must be binary.")

    probabilities = predictions["Predicted_Probability"]

    if not probabilities.between(0, 1).all():
        raise ValueError("Invalid prediction probabilities.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities.")

    if not set(demographics["CODE_GENDER"].unique()).issubset(
        {"F", "M", "XNA"}
    ):
        raise ValueError("Unexpected gender category.")

    if not set(predictions["Prediction_Result"].unique()).issubset(
        {"Correct", "Incorrect"}
    ):
        raise ValueError("Unexpected prediction result category.")

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (results["_merge"] != "both").any():
        raise ValueError("Some applicants could not be matched.")

    results.drop(
        columns=["_merge", "SK_ID_CURR"],
        inplace=True,
    )

    if not (
        results["Actual_Default"].astype(int)
        == results["TARGET"].astype(int)
    ).all():
        raise ValueError("Prediction targets do not match source targets.")

    # Verify the saved classification results.
    expected_result = np.where(
        results["Actual_Default"] == results["Predicted_Class"],
        "Correct",
        "Incorrect",
    )

    if not np.array_equal(
        results["Prediction_Result"].to_numpy(),
        expected_result,
    ):
        raise ValueError("Saved prediction results are inconsistent.")

    # Confidence is the probability assigned to the predicted class.
    results["Prediction_Confidence"] = np.where(
        results["Predicted_Class"] == 1,
        results["Predicted_Probability"],
        1 - results["Predicted_Probability"],
    )

    results["Prediction_Confidence"] = (
        results["Prediction_Confidence"].astype(float)
    )

    results["Is_Correct"] = (
        results["Actual_Default"] == results["Predicted_Class"]
    )

    results["Is_False_Positive"] = (
        (results["Actual_Default"] == 0)
        & (results["Predicted_Class"] == 1)
    )

    results["Is_False_Negative"] = (
        (results["Actual_Default"] == 1)
        & (results["Predicted_Class"] == 0)
    )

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

    print("Input validation and applicant matching passed.")
    print("Validation applicants:", len(results))

    return results


# ============================================================
# CONFIDENCE METRICS
# ============================================================

def safe_mean(values):
    return float(values.mean()) if len(values) else np.nan


def safe_median(values):
    return float(values.median()) if len(values) else np.nan


def calculate_confidence_metrics(
    gender,
    age_group,
    group_data,
):
    """Calculate confidence and error metrics for one group."""

    confidence = group_data["Prediction_Confidence"]

    correct = group_data[group_data["Is_Correct"]]
    incorrect = group_data[~group_data["Is_Correct"]]

    false_positives = group_data[
        group_data["Is_False_Positive"]
    ]

    false_negatives = group_data[
        group_data["Is_False_Negative"]
    ]

    total = len(group_data)

    actual_default = int(
        (group_data["Actual_Default"] == 1).sum()
    )

    actual_non_default = int(
        (group_data["Actual_Default"] == 0).sum()
    )

    row = {
        "Gender": gender,
        "Age_Group": age_group,
        "Intersectional_Group": (
            f"{gender}_{age_group.replace(' ', '')}"
        ),
        "Applicant_Count": total,
        "Actual_Default_Count": actual_default,
        "Actual_Non_Default_Count": actual_non_default,
        "Correct_Predictions": len(correct),
        "Incorrect_Predictions": len(incorrect),
        "False_Positives": len(false_positives),
        "False_Negatives": len(false_negatives),

        "Mean_Confidence_All": safe_mean(confidence),
        "Median_Confidence_All": safe_median(confidence),

        "Mean_Confidence_Correct": safe_mean(
            correct["Prediction_Confidence"]
        ),

        "Mean_Confidence_Incorrect": safe_mean(
            incorrect["Prediction_Confidence"]
        ),

        "Median_Confidence_Incorrect": safe_median(
            incorrect["Prediction_Confidence"]
        ),

        "Mean_False_Positive_Confidence": safe_mean(
            false_positives["Prediction_Confidence"]
        ),

        "Mean_False_Negative_Confidence": safe_mean(
            false_negatives["Prediction_Confidence"]
        ),
    }

    for threshold in HIGH_CONFIDENCE_THRESHOLDS:
        suffix = int(threshold * 100)

        high_errors = incorrect[
            incorrect["Prediction_Confidence"] >= threshold
        ]

        high_fp = false_positives[
            false_positives["Prediction_Confidence"] >= threshold
        ]

        high_fn = false_negatives[
            false_negatives["Prediction_Confidence"] >= threshold
        ]

        row[f"High_Confidence_Errors_{suffix}"] = len(high_errors)

        row[f"High_Confidence_Error_Rate_{suffix}"] = (
            len(high_errors) / len(incorrect)
            if len(incorrect)
            else np.nan
        )

        row[f"High_Confidence_Error_Share_{suffix}"] = (
            len(high_errors) / total
            if total
            else np.nan
        )

        row[f"High_Confidence_FP_{suffix}"] = len(high_fp)

        row[f"High_Confidence_FN_{suffix}"] = len(high_fn)

    return row


# ============================================================
# GROUP ELIGIBILITY
# ============================================================

def determine_eligibility(metrics):
    reasons = []

    if metrics["Applicant_Count"] < MIN_GROUP_SIZE:
        reasons.append("Insufficient total group support")

    if metrics["Actual_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append("Insufficient actual default support")

    if metrics["Actual_Non_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append("Insufficient actual non-default support")

    return {
        "Eligible_For_Comparison": len(reasons) == 0,
        "Exclusion_Reason": "; ".join(reasons) if reasons else "None",
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    results = load_data()

    print("\n========== POPULATION AUDIT ==========")

    gender_counts = results["CODE_GENDER"].value_counts().to_dict()

    print("Gender distribution:", gender_counts)

    xna_count = int(
        (results["CODE_GENDER"] == "XNA").sum()
    )

    print("XNA applicants excluded from F/M groups:", xna_count)

    group_rows = []

    for gender in GENDER_LABELS:
        for age_group in AGE_LABELS:

            group_data = results[
                (results["CODE_GENDER"] == gender)
                & (results["Age_Group"] == age_group)
            ].copy()

            metrics = calculate_confidence_metrics(
                gender,
                age_group,
                group_data,
            )

            metrics.update(determine_eligibility(metrics))

            group_rows.append(metrics)

    report = pd.DataFrame(group_rows)

    audit_report = pd.DataFrame([
        {
            "Gender": gender,
            "Applicant_Count": int(
                (results["CODE_GENDER"] == gender).sum()
            ),
            "Included_In_Primary_Analysis": gender in GENDER_LABELS,
            "Reason": (
                "Included"
                if gender in GENDER_LABELS
                else "Outside F/M primary comparison"
            ),
        }
        for gender in sorted(results["CODE_GENDER"].unique())
    ])

    # --------------------------------------------------------
    # VALIDATION CHECKS
    # --------------------------------------------------------

    if len(report) != 12:
        raise ValueError("Expected exactly 12 Gender x Age groups.")

    expected_population = int(
        results["CODE_GENDER"].isin(GENDER_LABELS).sum()
    )

    if report["Applicant_Count"].sum() != expected_population:
        raise ValueError("Group applicant counts do not reconcile.")

    if not np.isfinite(
        results["Prediction_Confidence"]
    ).all():
        raise ValueError("Non-finite prediction confidence.")

    if not results["Prediction_Confidence"].between(0, 1).all():
        raise ValueError("Prediction confidence outside [0, 1].")

    for threshold in HIGH_CONFIDENCE_THRESHOLDS:
        suffix = int(threshold * 100)

        if (
            report[f"High_Confidence_Errors_{suffix}"]
            > report["Incorrect_Predictions"]
        ).any():
            raise ValueError("High-confidence errors exceed total errors.")

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(OUTPUT_PATH, index=False)
    audit_report.to_csv(AUDIT_PATH, index=False)

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\n========== INTERSECTIONAL CONFIDENCE ANALYSIS ==========")

    display_columns = [
        "Intersectional_Group",
        "Applicant_Count",
        "Incorrect_Predictions",
        "Mean_Confidence_Correct",
        "Mean_Confidence_Incorrect",
        "High_Confidence_Errors_80",
        "High_Confidence_Errors_90",
        "High_Confidence_Errors_95",
        "Eligible_For_Comparison",
    ]

    print(
        report[display_columns].to_string(index=False)
    )

    print(
        "\nEligible groups:",
        int(report["Eligible_For_Comparison"].sum()),
    )

    print(
        "Excluded groups:",
        int((~report["Eligible_For_Comparison"]).sum()),
    )

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", AUDIT_PATH)

    print("\nIndependent test set was not accessed.")


if __name__ == "__main__":
    main()
