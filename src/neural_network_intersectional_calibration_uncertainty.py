
"""Estimate intersectional calibration uncertainty using bootstrap confidence intervals."""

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

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_uncertainty.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_uncertainty_audit.csv"
)

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

NUMBER_OF_BINS = 10
BOOTSTRAP_REPETITIONS = 500
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

GENDER_ORDER = ["F", "M"]

AGE_GROUP_ORDER = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

METRICS = [
    "Brier_Score",
    "Mean_Predicted_Probability",
    "Observed_Default_Rate",
    "Calibration_Gap",
    "Expected_Calibration_Error",
]


def load_validation_data():
    """Load saved validation predictions and matching demographics."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(RAW_DATA_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    if predictions.empty:
        raise ValueError("Validation predictions are empty.")

    if predictions["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs.")

    predictions["Actual_Default"] = pd.to_numeric(
        predictions["Actual_Default"],
        errors="raise",
    )

    predictions["Predicted_Probability"] = pd.to_numeric(
        predictions["Predicted_Probability"],
        errors="raise",
    )

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Actual labels must be binary.")

    probabilities = predictions["Predicted_Probability"]

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if not probabilities.between(0, 1).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    # Demographic columns only. TARGET is never loaded from raw data.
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

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError("Duplicate demographic applicant IDs.")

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
        raise ValueError("Unmatched validation demographics.")

    results.drop(
        columns=["SK_ID_CURR", "_merge"],
        inplace=True,
    )

    if len(results) != len(predictions):
        raise ValueError("Applicant count changed after merging.")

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
        raise ValueError("Unassigned age groups detected.")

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


def calculate_metrics(actual, probability):
    """Calculate calibration metrics for one sample."""

    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)

    if len(actual) == 0:
        raise ValueError("Cannot calculate metrics for an empty sample.")

    brier_score = float(
        brier_score_loss(actual, probability)
    )

    mean_probability = float(np.mean(probability))

    observed_rate = float(np.mean(actual))

    calibration_gap = (
        mean_probability - observed_rate
    )

    bin_edges = np.linspace(
        0,
        1,
        NUMBER_OF_BINS + 1,
    )

    bin_indices = np.digitize(
        probability,
        bin_edges[1:-1],
        right=False,
    )

    absolute_errors = []
    bin_weights = []

    for bin_index in range(NUMBER_OF_BINS):

        mask = bin_indices == bin_index

        if not mask.any():
            continue

        bin_gap = (
            float(np.mean(probability[mask]))
            - float(np.mean(actual[mask]))
        )

        absolute_errors.append(abs(bin_gap))

        bin_weights.append(
            float(np.sum(mask) / len(actual))
        )

    ece = float(
        np.sum(
            np.asarray(bin_weights)
            * np.asarray(absolute_errors)
        )
    )

    return {
        "Brier_Score": brier_score,
        "Mean_Predicted_Probability": mean_probability,
        "Observed_Default_Rate": observed_rate,
        "Calibration_Gap": calibration_gap,
        "Expected_Calibration_Error": ece,
    }


def create_eligible_groups(results):
    """Apply the existing intersectional eligibility criteria."""

    groups = []
    audit_rows = []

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
                reason = "Below minimum group size"
            elif default_support < MIN_CLASS_SUPPORT:
                reason = "Insufficient default support"
            elif non_default_support < MIN_CLASS_SUPPORT:
                reason = "Insufficient non-default support"
            else:
                reason = "Eligible"

            audit_rows.append(
                {
                    "Intersectional_Group": group_name,
                    "Applicant_Count": applicant_count,
                    "Actual_Default_Support": default_support,
                    "Actual_Non_Default_Support": non_default_support,
                    "Eligible_For_Bootstrap": eligible,
                    "Exclusion_Reason": reason,
                }
            )

            if eligible:
                groups.append((group_name, group))

    return groups, audit_rows


def bootstrap_group(
    group_name,
    group,
    random_generator,
):
    """Estimate percentile confidence intervals by applicant bootstrap."""

    actual = group["Actual_Default"].to_numpy(dtype=int)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    applicant_count = len(group)

    point_estimates = calculate_metrics(
        actual,
        probability,
    )

    bootstrap_values = {
        metric: np.empty(
            BOOTSTRAP_REPETITIONS,
            dtype=float,
        )
        for metric in METRICS
    }

    for repetition in range(BOOTSTRAP_REPETITIONS):

        sampled_indices = random_generator.integers(
            0,
            applicant_count,
            size=applicant_count,
        )

        sampled_actual = actual[sampled_indices]

        sampled_probability = probability[sampled_indices]

        sampled_metrics = calculate_metrics(
            sampled_actual,
            sampled_probability,
        )

        for metric in METRICS:
            bootstrap_values[metric][repetition] = (
                sampled_metrics[metric]
            )

    alpha = 1 - CONFIDENCE_LEVEL

    lower_percentile = 100 * (alpha / 2)

    upper_percentile = 100 * (1 - alpha / 2)

    rows = []

    for metric in METRICS:

        values = bootstrap_values[metric]

        lower_bound, upper_bound = np.percentile(
            values,
            [
                lower_percentile,
                upper_percentile,
            ],
        )

        rows.append(
            {
                "Intersectional_Group": group_name,
                "Applicant_Count": applicant_count,
                "Metric": metric,
                "Point_Estimate": point_estimates[metric],
                "Confidence_Level": CONFIDENCE_LEVEL,
                "Bootstrap_Repetitions": BOOTSTRAP_REPETITIONS,
                "CI_Lower": float(lower_bound),
                "CI_Upper": float(upper_bound),
                "CI_Width": float(upper_bound - lower_bound),
                "Bootstrap_Standard_Error": float(
                    np.std(values, ddof=1)
                ),
                "Bootstrap_Method": "Percentile",
            }
        )

    return rows


def validate_results(
    results_df,
    audit_df,
    expected_groups,
):
    """Validate bootstrap report structure and values."""

    expected_rows = (
        (expected_groups + 1) * len(METRICS)
    )

    if len(results_df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, got {len(results_df)}."
        )

    if results_df.duplicated(
        ["Intersectional_Group", "Metric"]
    ).any():
        raise ValueError("Duplicate group-metric rows detected.")

    numeric_columns = [
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "CI_Width",
        "Bootstrap_Standard_Error",
    ]

    if not np.isfinite(
        results_df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite bootstrap results detected.")

    if (
        results_df["CI_Lower"]
        > results_df["CI_Upper"]
    ).any():
        raise ValueError("Invalid confidence interval boundaries.")

    if (
        results_df["CI_Width"] < 0
    ).any():
        raise ValueError("Negative confidence interval width.")

    bounded_metrics = [
        "Brier_Score",
        "Mean_Predicted_Probability",
        "Observed_Default_Rate",
        "Expected_Calibration_Error",
    ]

    bounded_rows = results_df[
        results_df["Metric"].isin(bounded_metrics)
    ]

    if not bounded_rows[
        ["Point_Estimate", "CI_Lower", "CI_Upper"]
    ].apply(
        lambda column: column.between(0, 1).all()
    ).all():
        raise ValueError("A bounded metric is outside [0, 1].")

    if len(audit_df) != 12:
        raise ValueError("Expected exactly 12 intersectional audit groups.")

    if audit_df["Intersectional_Group"].duplicated().any():
        raise ValueError("Duplicate audit groups detected.")

    if int(audit_df["Eligible_For_Bootstrap"].sum()) != expected_groups:
        raise ValueError("Unexpected number of eligible groups.")


def main():
    """Run validation-only intersectional bootstrap analysis."""

    print("=" * 70)
    print("INTERSECTIONAL CALIBRATION BOOTSTRAP UNCERTAINTY ANALYSIS")
    print("=" * 70)

    results = load_validation_data()

    print(
        f"\nValidation applicants loaded: {len(results):,}"
    )

    print(
        "Independent test predictions are not accessed."
    )

    print(
        f"Bootstrap repetitions: {BOOTSTRAP_REPETITIONS}"
    )

    print(
        f"Confidence level: {CONFIDENCE_LEVEL:.0%}"
    )

    groups, audit_rows = create_eligible_groups(results)

    if not groups:
        raise ValueError("No eligible intersectional groups found.")

    random_generator = np.random.default_rng(
        RANDOM_STATE
    )

    output_rows = []

    # Overall validation population.
    all_groups = [
        ("Overall", results),
        *groups,
    ]

    for group_name, group in all_groups:

        print(
            f"\nBootstrapping {group_name}: "
            f"{len(group):,} applicants"
        )

        group_rows = bootstrap_group(
            group_name,
            group,
            random_generator,
        )

        output_rows.extend(group_rows)

    results_df = pd.DataFrame(output_rows)

    audit_df = pd.DataFrame(audit_rows)

    validate_results(
        results_df,
        audit_df,
        expected_groups=len(groups),
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    audit_df.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 70)
    print("BOOTSTRAP ANALYSIS SUMMARY")
    print("=" * 70)

    print(
        f"\nEligible intersectional groups: {len(groups)}"
    )

    print(
        f"Total populations analyzed: {len(groups) + 1}"
    )

    print(
        f"Confidence interval rows: {len(results_df)}"
    )

    print(
        f"Excluded groups: "
        f"{int((~audit_df['Eligible_For_Bootstrap']).sum())}"
    )

    print("\nOverall bootstrap estimates:")

    print(
        results_df[
            results_df["Intersectional_Group"] == "Overall"
        ][
            [
                "Metric",
                "Point_Estimate",
                "CI_Lower",
                "CI_Upper",
                "CI_Width",
            ]
        ].to_string(index=False)
    )

    print("\nSaved reports:")

    print(f" - {OUTPUT_PATH}")

    print(f" - {AUDIT_OUTPUT_PATH}")

    print("\nValidation-only bootstrap analysis completed.")


if __name__ == "__main__":
    main()
