
"""Analyze classification errors across Gender x Age groups."""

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
    "reports/neural_network_intersectional_error_analysis.csv"
)

AUDIT_PATH = Path(
    "reports/neural_network_intersectional_error_analysis_audit.csv"
)

SELECTED_THRESHOLD = 0.654183

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

AGE_BINS = [
    0, 25, 35, 45, 55, 65, np.inf
]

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

    required_predictions = {
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    }

    if not required_predictions.issubset(
        predictions.columns
    ):
        raise ValueError(
            "Required prediction columns are missing."
        )

    if predictions.empty:
        raise ValueError("Predictions are empty.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in predictions."
        )

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in demographics."
        )

    if predictions[
        list(required_predictions)
    ].isna().any().any():
        raise ValueError(
            "Missing values in prediction data."
        )

    if demographics[
        [
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ]
    ].isna().any().any():
        raise ValueError(
            "Missing demographic values."
        )

    if not set(
        predictions["Actual_Default"].unique()
    ).issubset({0, 1}):
        raise ValueError(
            "Actual targets must be binary."
        )

    if not set(
        predictions["Predicted_Class"].unique()
    ).issubset({0, 1}):
        raise ValueError(
            "Predicted classes must be binary."
        )

    if not predictions[
        "Predicted_Probability"
    ].between(0, 1).all():
        raise ValueError(
            "Invalid prediction probabilities."
        )

    if not np.isfinite(
        predictions["Predicted_Probability"]
    ).all():
        raise ValueError(
            "Non-finite prediction probabilities."
        )

    if not set(
        demographics["CODE_GENDER"].unique()
    ).issubset({"F", "M", "XNA"}):
        raise ValueError(
            "Unexpected gender category."
        )

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = results[
        results["_merge"] != "both"
    ]

    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} applicants could not be matched."
        )

    results.drop(
        columns=["_merge", "SK_ID_CURR"],
        inplace=True,
    )

    if not (
        results["Actual_Default"].astype(int)
        == results["TARGET"].astype(int)
    ).all():
        raise ValueError(
            "Prediction targets do not match source targets."
        )

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if not (
        results["Age_Years"] > 0
    ).all():
        raise ValueError("Invalid applicant ages.")

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError(
            "Some applicants have no age group."
        )

    print("Input validation and applicant matching passed.")
    print("Validation applicants:", len(results))

    return results


# ============================================================
# ERROR METRICS
# ============================================================

def calculate_error_metrics(
    gender,
    age_group,
    group_data,
):
    """Calculate classification errors for one intersection."""

    y_true = group_data[
        "Actual_Default"
    ].astype(int)

    y_pred = group_data[
        "Predicted_Class"
    ].astype(int)

    tn = int(
        ((y_true == 0) & (y_pred == 0)).sum()
    )

    fp = int(
        ((y_true == 0) & (y_pred == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (y_pred == 0)).sum()
    )

    tp = int(
        ((y_true == 1) & (y_pred == 1)).sum()
    )

    total = len(group_data)

    actual_default = tp + fn
    actual_non_default = tn + fp

    predicted_default = tp + fp
    predicted_non_default = tn + fn

    def safe_divide(numerator, denominator):
        if denominator == 0:
            return np.nan

        return numerator / denominator

    return {
        "Gender": gender,
        "Age_Group": age_group,
        "Intersectional_Group": (
            f"{gender}_{age_group.replace(' ', '')}"
        ),

        "Applicant_Count": total,

        "Actual_Default_Count": actual_default,
        "Actual_Non_Default_Count": actual_non_default,

        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,

        "Total_Classification_Errors": fp + fn,

        "False_Positive_Rate": safe_divide(
            fp,
            actual_non_default,
        ),

        "False_Negative_Rate": safe_divide(
            fn,
            actual_default,
        ),

        "False_Discovery_Rate": safe_divide(
            fp,
            predicted_default,
        ),

        "False_Omission_Rate": safe_divide(
            fn,
            predicted_non_default,
        ),

        "Overall_Error_Rate": safe_divide(
            fp + fn,
            total,
        ),

        "False_Positive_Share_Of_All_Errors": (
            safe_divide(fp, fp + fn)
        ),

        "False_Negative_Share_Of_All_Errors": (
            safe_divide(fn, fp + fn)
        ),
    }


# ============================================================
# GROUP ELIGIBILITY
# ============================================================

def determine_eligibility(metrics):
    """Apply the existing intersectional eligibility rules."""

    reasons = []

    if metrics["Applicant_Count"] < MIN_GROUP_SIZE:
        reasons.append(
            "Insufficient total group support"
        )

    if metrics["Actual_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append(
            "Insufficient actual default support"
        )

    if metrics["Actual_Non_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append(
            "Insufficient actual non-default support"
        )

    return {
        "Eligible_For_Fairness_Comparison": (
            len(reasons) == 0
        ),
        "Exclusion_Reason": (
            "; ".join(reasons)
            if reasons
            else "None"
        ),
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    results = load_data()

    print("\n========== POPULATION AUDIT ==========")

    gender_counts = (
        results["CODE_GENDER"]
        .value_counts()
        .to_dict()
    )

    print("Gender distribution:", gender_counts)

    xna_count = int(
        (results["CODE_GENDER"] == "XNA").sum()
    )

    print("XNA applicants excluded from F/M groups:", xna_count)

    audit_rows = []

    for gender in sorted(
        results["CODE_GENDER"].unique()
    ):

        count = int(
            (results["CODE_GENDER"] == gender).sum()
        )

        audit_rows.append({
            "Gender": gender,
            "Applicant_Count": count,
            "Included_In_Primary_Analysis": (
                gender in GENDER_LABELS
            ),
            "Reason": (
                "Included"
                if gender in GENDER_LABELS
                else "Outside F/M primary comparison"
            ),
        })

    group_rows = []

    for gender in GENDER_LABELS:

        for age_group in AGE_LABELS:

            group_data = results[
                (results["CODE_GENDER"] == gender)
                & (results["Age_Group"] == age_group)
            ].copy()

            metrics = calculate_error_metrics(
                gender,
                age_group,
                group_data,
            )

            metrics.update(
                determine_eligibility(metrics)
            )

            group_rows.append(metrics)

    error_report = pd.DataFrame(group_rows)

    audit_report = pd.DataFrame(audit_rows)

    # --------------------------------------------------------
    # VALIDATION CHECKS
    # --------------------------------------------------------

    if len(error_report) != 12:
        raise ValueError(
            "Expected exactly 12 Gender x Age groups."
        )

    if (
        error_report["Applicant_Count"].sum()
        != int(results["CODE_GENDER"].isin(
            GENDER_LABELS
        ).sum())
    ):
        raise ValueError(
            "Group applicant counts do not reconcile."
        )

    confusion_total = (
        error_report["True_Negatives"]
        + error_report["False_Positives"]
        + error_report["False_Negatives"]
        + error_report["True_Positives"]
    )

    if not (
        confusion_total
        == error_report["Applicant_Count"]
    ).all():
        raise ValueError(
            "Confusion-matrix counts do not reconcile."
        )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    error_report.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    audit_report.to_csv(
        AUDIT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\n========== INTERSECTIONAL ERROR ANALYSIS ==========")

    display_columns = [
        "Intersectional_Group",
        "Applicant_Count",
        "False_Positives",
        "False_Negatives",
        "False_Positive_Rate",
        "False_Negative_Rate",
        "False_Discovery_Rate",
        "False_Omission_Rate",
        "Overall_Error_Rate",
        "Eligible_For_Fairness_Comparison",
    ]

    print(
        error_report[display_columns].to_string(
            index=False
        )
    )

    print("\nEligible groups:",
          int(error_report[
              "Eligible_For_Fairness_Comparison"
          ].sum()))

    print("Excluded groups:",
          int((~error_report[
              "Eligible_For_Fairness_Comparison"
          ]).sum()))

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", AUDIT_PATH)

    print("\nIndependent test set was not accessed.")


if __name__ == "__main__":
    main()
