
"""
Neural Network Intersectional Fairness Analysis
Home Credit Default Risk Prediction

Evaluates fairness across Gender x Age intersectional groups.

Uses validation predictions only.
The independent test set is never used.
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

DATA_PATH = Path(
    "data/raw/application_train.csv"
)

GROUP_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_metrics.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_summary.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_audit.csv"
)

SELECTED_THRESHOLD = 0.654183

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

ROUNDING_TOLERANCE = 0.0000005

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
# INPUT VALIDATION
# ============================================================

def validate_inputs(predictions, demographics):
    """Validate prediction and demographic records."""

    required_prediction_columns = {
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    }

    required_demographic_columns = {
        "SK_ID_CURR",
        "CODE_GENDER",
        "DAYS_BIRTH",
        "TARGET",
    }

    if not required_prediction_columns.issubset(
        predictions.columns
    ):
        raise ValueError(
            "Missing required prediction columns."
        )

    if not required_demographic_columns.issubset(
        demographics.columns
    ):
        raise ValueError(
            "Missing required demographic columns."
        )

    if predictions.empty:
        raise ValueError("Prediction dataset is empty.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in predictions."
        )

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in demographics."
        )

    if predictions[
        list(required_prediction_columns)
    ].isna().any().any():
        raise ValueError(
            "Missing values in prediction inputs."
        )

    if demographics[
        list(required_demographic_columns)
    ].isna().any().any():
        raise ValueError(
            "Missing values in demographic inputs."
        )

    if not set(
        predictions["Predicted_Class"].unique()
    ).issubset({0, 1}):
        raise ValueError(
            "Predicted classes must be binary."
        )

    if not set(
        predictions["Actual_Default"].unique()
    ).issubset({0, 1}):
        raise ValueError(
            "Actual targets must be binary."
        )

    if not predictions[
        "Predicted_Probability"
    ].between(0, 1).all():
        raise ValueError(
            "Invalid prediction probabilities."
        )

    if not set(
        demographics["CODE_GENDER"].unique()
    ).issubset({"F", "M", "XNA"}):
        raise ValueError(
            "Unexpected gender category."
        )

    if not np.isfinite(
        predictions["Predicted_Probability"]
    ).all():
        raise ValueError(
            "Non-finite prediction probabilities."
        )

    print("Input validation passed.")


# ============================================================
# THRESHOLD VALIDATION
# ============================================================

def validate_threshold_consistency(predictions):
    """
    Validate saved classes while accounting for six-decimal
    probability rounding in the CSV.

    Original Predicted_Class values are preserved.
    """

    expected = (
        predictions["Predicted_Probability"]
        >= SELECTED_THRESHOLD
    ).astype(int)

    saved = predictions[
        "Predicted_Class"
    ].astype(int)

    mismatch_mask = (
        expected.to_numpy() != saved.to_numpy()
    )

    mismatch_count = int(
        mismatch_mask.sum()
    )

    if mismatch_count:

        probabilities = predictions.loc[
            mismatch_mask,
            "Predicted_Probability"
        ]

        distances = (
            probabilities - SELECTED_THRESHOLD
        ).abs()

        if not (
            distances <= ROUNDING_TOLERANCE
        ).all():

            raise ValueError(
                "Prediction mismatch exceeds CSV rounding tolerance."
            )

        print(
            "Rounding-related mismatches:",
            mismatch_count
        )

    else:
        print("No threshold mismatches detected.")

    print(
        "Original saved prediction classes preserved."
    )


# ============================================================
# INTERSECTIONAL METRICS
# ============================================================

def calculate_intersectional_metrics(
    gender,
    age_group,
    group_data,
):
    """Calculate classification metrics for one intersection."""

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

    actual_positive = tp + fn
    actual_negative = tn + fp
    predicted_positive = tp + fp

    selection_rate = (
        predicted_positive / total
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

    f1_denominator = (
        2 * tp + fp + fn
    )

    f1_score = (
        2 * tp / f1_denominator
        if f1_denominator > 0
        else np.nan
    )

    actual_default_rate = (
        actual_positive / total
        if total > 0
        else np.nan
    )

    return {
        "Gender": gender,
        "Age_Group": age_group,
        "Intersectional_Group": (
            f"{gender}_{age_group.replace(' ', '')}"
        ),
        "Applicant_Count": total,
        "Actual_Default_Count": actual_positive,
        "Actual_Non_Default_Count": actual_negative,
        "Actual_Default_Rate": actual_default_rate,
        "Predicted_Default_Count": predicted_positive,
        "Selection_Rate": selection_rate,
        "True_Positive_Rate": tpr,
        "False_Positive_Rate": fpr,
        "Precision": precision,
        "Recall": tpr,
        "F1_Score": f1_score,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,
    }


# ============================================================
# GROUP ELIGIBILITY
# ============================================================

def determine_eligibility(metrics):
    """Determine whether a group can enter fairness comparisons."""

    reasons = []

    if metrics["Applicant_Count"] < MIN_GROUP_SIZE:
        reasons.append(
            "Insufficient total group support"
        )

    if metrics["Actual_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append(
            "Insufficient actual positive support"
        )

    if metrics["Actual_Non_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append(
            "Insufficient actual negative support"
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
# FAIRNESS SUMMARY
# ============================================================

def calculate_intersectional_summary(group_metrics):
    """Calculate fairness gaps across eligible intersections."""

    eligible = group_metrics[
        group_metrics[
            "Eligible_For_Fairness_Comparison"
        ]
    ].copy()

    if len(eligible) < 2:
        raise ValueError(
            "At least two eligible groups are required "
            "for fairness comparison."
        )

    selection = eligible[
        "Selection_Rate"
    ]

    tpr = eligible[
        "True_Positive_Rate"
    ]

    fpr = eligible[
        "False_Positive_Rate"
    ]

    dp_difference = (
        selection.max() - selection.min()
    )

    dp_ratio = (
        selection.min() / selection.max()
        if selection.max() > 0
        else np.nan
    )

    tpr_difference = (
        tpr.max() - tpr.min()
    )

    fpr_difference = (
        fpr.max() - fpr.min()
    )

    equalized_odds = max(
        tpr_difference,
        fpr_difference,
    )

    return {
        "Group_Type": "Gender x Age",
        "Selected_Threshold": SELECTED_THRESHOLD,
        "Minimum_Group_Size_Required": MIN_GROUP_SIZE,
        "Minimum_Class_Count_Required": MIN_CLASS_COUNT,
        "Total_Intersectional_Groups": len(group_metrics),
        "Eligible_Groups": len(eligible),
        "Excluded_Groups": (
            len(group_metrics) - len(eligible)
        ),
        "Total_Applicants_In_Eligible_Groups": int(
            eligible["Applicant_Count"].sum()
        ),
        "Demographic_Parity_Difference": dp_difference,
        "Demographic_Parity_Ratio": dp_ratio,
        "Equal_Opportunity_Difference": tpr_difference,
        "False_Positive_Rate_Difference": fpr_difference,
        "Equalized_Odds_Difference": equalized_odds,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("NEURAL NETWORK INTERSECTIONAL FAIRNESS ANALYSIS")
    print("=" * 85)

    print("\nSelected threshold:", SELECTED_THRESHOLD)
    print("Minimum group size:", MIN_GROUP_SIZE)
    print("Minimum class support:", MIN_CLASS_COUNT)

    # --------------------------------------------------------
    # LOAD VALIDATION PREDICTIONS
    # --------------------------------------------------------

    print("\nLoading validation predictions...")

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    print(
        "Prediction records:",
        len(predictions)
    )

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

    validate_inputs(
        predictions,
        demographics,
    )

    validate_threshold_consistency(
        predictions
    )

    # --------------------------------------------------------
    # MATCH APPLICANTS
    # --------------------------------------------------------

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (
        results["_merge"] == "both"
    ).all():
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

    print(
        "Applicant matching and target checks passed."
    )

    # --------------------------------------------------------
    # CREATE AGE GROUPS
    # --------------------------------------------------------

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if not (
        results["Age_Years"] > 0
    ).all():
        raise ValueError(
            "Invalid applicant ages."
        )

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

    # --------------------------------------------------------
    # GENDER AUDIT
    # --------------------------------------------------------

    print("\n========== POPULATION AUDIT ==========")

    gender_counts = (
        results["CODE_GENDER"]
        .value_counts()
    )

    print(
        "\nGender distribution:"
    )

    print(gender_counts.to_string())

    excluded_gender = results[
        ~results["CODE_GENDER"].isin(
            GENDER_LABELS
        )
    ].copy()

    print(
        "\nExcluded non-F/M applicants:",
        len(excluded_gender)
    )

    audit_rows = []

    for gender in sorted(
        results["CODE_GENDER"].unique()
    ):

        subset = results[
            results["CODE_GENDER"] == gender
        ]

        audit_rows.append({
            "Gender": gender,
            "Applicant_Count": len(subset),
            "Included_In_Primary_Analysis": (
                gender in GENDER_LABELS
            ),
            "Reason": (
                "Included"
                if gender in GENDER_LABELS
                else "Outside F/M primary comparison"
            ),
        })

    # --------------------------------------------------------
    # INTERSECTIONAL GROUP ANALYSIS
    # --------------------------------------------------------

    print(
        "\n========== INTERSECTIONAL GROUP METRICS =========="
    )

    group_rows = []

    for gender in GENDER_LABELS:

        for age_group in AGE_LABELS:

            group_data = results[
                (results["CODE_GENDER"] == gender)
                & (results["Age_Group"] == age_group)
            ].copy()

            metrics = calculate_intersectional_metrics(
                gender,
                age_group,
                group_data,
            )

            eligibility = determine_eligibility(
                metrics
            )

            metrics.update(
                eligibility
            )

            group_rows.append(metrics)

            print(
                f"\n{gender} | {age_group}"
            )

            print(
                "Applicants:",
                metrics["Applicant_Count"]
            )

            print(
                "Actual defaults:",
                metrics["Actual_Default_Count"]
            )

            print(
                "Actual non-defaults:",
                metrics["Actual_Non_Default_Count"]
            )

            print(
                "Eligible:",
                metrics["Eligible_For_Fairness_Comparison"]
            )

            if not metrics[
                "Eligible_For_Fairness_Comparison"
            ]:
                print(
                    "Exclusion reason:",
                    metrics["Exclusion_Reason"]
                )

    group_report = pd.DataFrame(
        group_rows
    )

    if len(group_report) != 12:
        raise ValueError(
            "Expected exactly 12 intersectional groups."
        )

    # --------------------------------------------------------
    # FAIRNESS SUMMARY
    # --------------------------------------------------------

    print(
        "\n========== INTERSECTIONAL FAIRNESS SUMMARY =========="
    )

    summary = calculate_intersectional_summary(
        group_report
    )

    summary_report = pd.DataFrame(
        [summary]
    )

    print(
        summary_report.round(4).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    GROUP_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    group_report.to_csv(
        GROUP_OUTPUT_PATH,
        index=False,
    )

    summary_report.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
    )

    audit_report = pd.DataFrame(
        audit_rows
    )

    audit_report.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    print(
        "\n========== OUTPUT VALIDATION =========="
    )

    for path in [
        GROUP_OUTPUT_PATH,
        SUMMARY_OUTPUT_PATH,
        AUDIT_OUTPUT_PATH,
    ]:

        saved = pd.read_csv(path)

        print(
            f"\n{path.name}"
        )

        print("Shape:", saved.shape)

        print(
            "Duplicate rows:",
            saved.duplicated().sum()
        )

    print(
        "\nGroup report missing values:",
        group_report.isna().sum().sum()
    )

    print(
        "Summary report missing values:",
        summary_report.isna().sum().sum()
    )

    print(
        "\nSaved group metrics:",
        GROUP_OUTPUT_PATH
    )

    print(
        "Saved fairness summary:",
        SUMMARY_OUTPUT_PATH
    )

    print(
        "Saved population audit:",
        AUDIT_OUTPUT_PATH
    )

    print(
        "\nIndependent test set: Not used."
    )

    print(
        "\n" + "=" * 85
    )

    print(
        "INTERSECTIONAL FAIRNESS ANALYSIS COMPLETED"
    )

    print(
        "=" * 85
    )


if __name__ == "__main__":
    main()
