
"""
Neural Network Fairness Metrics
Home Credit Default Risk Prediction

Evaluates demographic parity, equal opportunity,
and equalized odds across gender and age groups.

Uses validation predictions only.
The independent test set is not used.
"""

import numpy as np
import pandas as pd


PREDICTIONS_PATH = (
    "reports/neural_network_individual_predictions.csv"
)

DATA_PATH = "data/raw/application_train.csv"

GROUP_OUTPUT_PATH = (
    "reports/neural_network_fairness_group_metrics.csv"
)

SUMMARY_OUTPUT_PATH = (
    "reports/neural_network_fairness_summary.csv"
)

SELECTED_THRESHOLD = 0.654183

MIN_GROUP_SIZE = 100

AGE_BINS = [
    0,
    25,
    35,
    45,
    55,
    65,
    np.inf
]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+"
]


def calculate_group_metrics(
    group_type,
    group_name,
    group_data
):

    y_true = group_data["Actual_Default"]

    y_pred = group_data["Predicted_Class"]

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

    # Predicted positive rate / selection rate.
    selection_rate = (
        (tp + fp) / total
        if total > 0
        else np.nan
    )

    # True positive rate / recall.
    true_positive_rate = (
        tp / actual_positive
        if actual_positive > 0
        else np.nan
    )

    # False positive rate.
    false_positive_rate = (
        fp / actual_negative
        if actual_negative > 0
        else np.nan
    )

    # Actual default prevalence.
    actual_default_rate = (
        actual_positive / total
        if total > 0
        else np.nan
    )

    return {

        "Group_Type": group_type,

        "Group": group_name,

        "Applicant_Count": total,

        "Actual_Default_Count": actual_positive,

        "Actual_Default_Rate": actual_default_rate,

        "Predicted_Default_Count": tp + fp,

        "Selection_Rate": selection_rate,

        "True_Positive_Rate": true_positive_rate,

        "False_Positive_Rate": false_positive_rate,

        "True_Negatives": tn,

        "False_Positives": fp,

        "False_Negatives": fn,

        "True_Positives": tp
    }


def calculate_fairness_summary(
    group_type,
    group_metrics
):

    selection_rates = group_metrics[
        "Selection_Rate"
    ].dropna()

    true_positive_rates = group_metrics[
        "True_Positive_Rate"
    ].dropna()

    false_positive_rates = group_metrics[
        "False_Positive_Rate"
    ].dropna()

    # Demographic parity.
    dp_difference = (
        selection_rates.max() - selection_rates.min()
    )

    dp_ratio = (
        selection_rates.min() / selection_rates.max()
        if selection_rates.max() > 0
        else np.nan
    )

    # Equal opportunity.
    tpr_difference = (
        true_positive_rates.max()
        - true_positive_rates.min()
    )

    # False positive rate gap.
    fpr_difference = (
        false_positive_rates.max()
        - false_positive_rates.min()
    )

    # Equalized odds considers both TPR and FPR gaps.
    equalized_odds_difference = max(
        tpr_difference,
        fpr_difference
    )

    return {

        "Group_Type": group_type,

        "Number_Of_Groups": len(group_metrics),

        "Total_Applicants": int(
            group_metrics["Applicant_Count"].sum()
        ),

        "Demographic_Parity_Difference": dp_difference,

        "Demographic_Parity_Ratio": dp_ratio,

        "Equal_Opportunity_Difference": tpr_difference,

        "False_Positive_Rate_Difference": fpr_difference,

        "Equalized_Odds_Difference": equalized_odds_difference
    }


def main():

    print("=" * 75)

    print("NEURAL NETWORK FAIRNESS METRICS")

    print("=" * 75)

    print("\nLoading individual validation predictions...")

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    print(
        "Prediction records:",
        len(predictions)
    )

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

    # Match demographics using applicant IDs.
    results = predictions.merge(
        demographic_data,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one"
    )

    # Validate applicant matching.
    assert len(results) == len(predictions)

    assert results["CODE_GENDER"].notna().all()

    assert results["DAYS_BIRTH"].notna().all()

    assert results["TARGET"].notna().all()

    assert (
        results["Actual_Default"].to_numpy()
        == results["TARGET"].to_numpy()
    ).all(), "Target mismatch detected!"

    assert set(
        results["Predicted_Class"].unique()
    ).issubset({0, 1})

    print("Applicant matching and target checks passed.")

    # Convert negative DAYS_BIRTH into positive years.
    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    assert (results["Age_Years"] > 0).all()

    # Assign age groups.
    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False
    )

    assert results["Age_Group"].notna().all()

    group_rows = []

    summary_rows = []

    # -------------------------------------------------
    # GENDER FAIRNESS
    # -------------------------------------------------

    print("\n========== GENDER FAIRNESS ==========")

    gender_results = results[
        results["CODE_GENDER"].isin(["F", "M"])
    ].copy()

    gender_metrics = []

    for gender in ["F", "M"]:

        group_data = gender_results[
            gender_results["CODE_GENDER"] == gender
        ]

        if len(group_data) < MIN_GROUP_SIZE:

            print(
                f"Skipping {gender}: insufficient sample size."
            )

            continue

        metrics = calculate_group_metrics(
            "Gender",
            gender,
            group_data
        )

        gender_metrics.append(metrics)

        group_rows.append(metrics)

    gender_metrics_df = pd.DataFrame(
        gender_metrics
    )

    if len(gender_metrics_df) >= 2:

        gender_summary = calculate_fairness_summary(
            "Gender",
            gender_metrics_df
        )

        summary_rows.append(gender_summary)

        print(
            pd.DataFrame([gender_summary])
            .round(4)
            .to_string(index=False)
        )

    print("\nExcluded gender groups:")

    print(
        results.loc[
            ~results["CODE_GENDER"].isin(["F", "M"]),
            "CODE_GENDER"
        ].value_counts()
    )

    # -------------------------------------------------
    # AGE FAIRNESS
    # -------------------------------------------------

    print("\n========== AGE FAIRNESS ==========")

    age_metrics = []

    for age_group in AGE_LABELS:

        group_data = results[
            results["Age_Group"] == age_group
        ]

        if len(group_data) < MIN_GROUP_SIZE:

            print(
                f"Skipping {age_group}: insufficient sample size."
            )

            continue

        metrics = calculate_group_metrics(
            "Age",
            age_group,
            group_data
        )

        age_metrics.append(metrics)

        group_rows.append(metrics)

    age_metrics_df = pd.DataFrame(
        age_metrics
    )

    if len(age_metrics_df) >= 2:

        age_summary = calculate_fairness_summary(
            "Age",
            age_metrics_df
        )

        summary_rows.append(age_summary)

        print(
            pd.DataFrame([age_summary])
            .round(4)
            .to_string(index=False)
        )

    # -------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------

    group_report = pd.DataFrame(
        group_rows
    )

    summary_report = pd.DataFrame(
        summary_rows
    )

    if group_report.empty or summary_report.empty:

        raise ValueError(
            "Fairness evaluation produced insufficient results."
        )

    group_report.to_csv(
        GROUP_OUTPUT_PATH,
        index=False
    )

    summary_report.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False
    )

    print("\n========== GROUP METRICS ==========")

    print(
        group_report.round(4).to_string(index=False)
    )

    print("\n========== FAIRNESS SUMMARY ==========")

    print(
        summary_report.round(4).to_string(index=False)
    )

    print("\nSelected threshold:", SELECTED_THRESHOLD)

    print("Minimum group size:", MIN_GROUP_SIZE)

    print("\nSaved:", GROUP_OUTPUT_PATH)

    print("Saved:", SUMMARY_OUTPUT_PATH)

    print("\nFairness metrics evaluation completed!")


if __name__ == "__main__":

    main()
