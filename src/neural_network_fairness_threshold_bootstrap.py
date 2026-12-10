
"""
Threshold-wise Fairness Bootstrap Confidence Intervals
======================================================

Evaluates demographic fairness uncertainty across multiple classification
thresholds using validation data only.

Bootstrap strategy:
- Resample independently within each demographic subgroup.
- Preserve each subgroup's original sample size.
- Calculate fairness gaps for every threshold.
- Use percentile-based 95% confidence intervals.

No independent test data is used.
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

RAW_DATA_PATH = Path(
    "data/raw/application_train.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_fairness_threshold_bootstrap_ci.csv"
)

THRESHOLDS = np.array(
    [0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, 0.80],
    dtype=float,
)

BOOTSTRAP_ITERATIONS = 1000
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]


# ============================================================
# FAIRNESS METRICS
# ============================================================

def calculate_group_rates(y_true, probabilities, thresholds):
    """
    Calculate selection rate, TPR and FPR for each threshold.
    """

    y_true = np.asarray(y_true, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    positive_mask = y_true == 1
    negative_mask = y_true == 0

    positive_count = positive_mask.sum()
    negative_count = negative_mask.sum()

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "A subgroup bootstrap sample contains only one class."
        )

    predicted_positive = (
        probabilities[None, :] >= thresholds[:, None]
    )

    selection_rate = predicted_positive.mean(axis=1)

    true_positive_rate = (
        predicted_positive[:, positive_mask].mean(axis=1)
    )

    false_positive_rate = (
        predicted_positive[:, negative_mask].mean(axis=1)
    )

    return np.column_stack(
        [
            selection_rate,
            true_positive_rate,
            false_positive_rate,
        ]
    )


def calculate_fairness_gaps(group_rates):
    """
    Calculate demographic fairness gaps across subgroups.

    group_rates shape:
        (number_of_thresholds, number_of_groups, 3)

    Last dimension:
        0 = Selection rate
        1 = True positive rate
        2 = False positive rate
    """

    selection_rates = group_rates[:, :, 0]
    true_positive_rates = group_rates[:, :, 1]
    false_positive_rates = group_rates[:, :, 2]

    dp_difference = (
        selection_rates.max(axis=1)
        - selection_rates.min(axis=1)
    )

    eopp_difference = (
        true_positive_rates.max(axis=1)
        - true_positive_rates.min(axis=1)
    )

    fpr_difference = (
        false_positive_rates.max(axis=1)
        - false_positive_rates.min(axis=1)
    )

    eodds_difference = np.maximum(
        eopp_difference,
        fpr_difference,
    )

    return {
        "Demographic_Parity_Difference": dp_difference,
        "Equal_Opportunity_Difference": eopp_difference,
        "False_Positive_Rate_Difference": fpr_difference,
        "Equalized_Odds_Difference": eodds_difference,
    }


# ============================================================
# LOAD AND MATCH VALIDATION PREDICTIONS
# ============================================================

def load_validation_data():

    print("Loading individual validation predictions...")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing = set(required_prediction_columns) - set(
        predictions.columns
    )

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    predictions = predictions[
        required_prediction_columns
    ].copy()

    predictions["Applicant_ID"] = predictions[
        "Applicant_ID"
    ].astype(int)

    predictions["Actual_Default"] = predictions[
        "Actual_Default"
    ].astype(int)

    predictions["Predicted_Probability"] = predictions[
        "Predicted_Probability"
    ].astype(float)

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Applicant_ID values found."
        )

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    if not predictions[
        "Predicted_Probability"
    ].between(0, 1).all():
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    print(f"Validation predictions: {len(predictions):,}")

    print("\nLoading demographic information...")

    demographics = pd.read_csv(
        RAW_DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    demographics = demographics.rename(
        columns={
            "SK_ID_CURR": "Applicant_ID",
            "TARGET": "Raw_Target",
        }
    )

    merged = predictions.merge(
        demographics,
        on="Applicant_ID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError(
            "Some validation applicants could not be matched."
        )

    merged = merged.drop(columns="_merge")

    if not (
        merged["Actual_Default"] == merged["Raw_Target"]
    ).all():
        raise ValueError(
            "Actual_Default does not match the raw TARGET."
        )

    print("Applicant demographic matching successful.")

    merged["AGE_YEARS"] = (
        -merged["DAYS_BIRTH"] / 365.25
    )

    merged["AGE_GROUP"] = pd.cut(
        merged["AGE_YEARS"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    print("\nGender distribution:")
    print(merged["CODE_GENDER"].value_counts())

    print("\nAge-group distribution:")
    print(merged["AGE_GROUP"].value_counts())

    return merged


# ============================================================
# PREPARE DEMOGRAPHIC GROUPS
# ============================================================

def prepare_groups(data):

    groups = {}

    gender_data = data[
        data["CODE_GENDER"].isin(["F", "M"])
    ].copy()

    groups["Gender"] = []

    for gender in ["F", "M"]:

        subset = gender_data[
            gender_data["CODE_GENDER"] == gender
        ]

        groups["Gender"].append(
            (
                gender,
                subset["Actual_Default"].to_numpy(),
                subset["Predicted_Probability"].to_numpy(),
            )
        )

    age_data = data.dropna(
        subset=["AGE_GROUP"]
    ).copy()

    groups["Age"] = []

    for age_group in AGE_LABELS:

        subset = age_data[
            age_data["AGE_GROUP"] == age_group
        ]

        groups["Age"].append(
            (
                age_group,
                subset["Actual_Default"].to_numpy(),
                subset["Predicted_Probability"].to_numpy(),
            )
        )

    for group_type, subgroup_list in groups.items():

        print(f"\n{group_type} subgroup sizes:")

        for name, y_true, probabilities in subgroup_list:

            positive_count = int((y_true == 1).sum())
            negative_count = int((y_true == 0).sum())

            print(
                f"{name}: n={len(y_true):,}, "
                f"defaults={positive_count:,}, "
                f"non_defaults={negative_count:,}"
            )

            if positive_count == 0 or negative_count == 0:
                raise ValueError(
                    f"{group_type}/{name} lacks one target class."
                )

    return groups


# ============================================================
# POINT ESTIMATES
# ============================================================

def calculate_point_estimates(groups):

    point_estimates = {}

    for group_type, subgroup_list in groups.items():

        group_rates = []

        for name, y_true, probabilities in subgroup_list:

            rates = calculate_group_rates(
                y_true,
                probabilities,
                THRESHOLDS,
            )

            group_rates.append(rates)

        group_rates = np.stack(
            group_rates,
            axis=1,
        )

        point_estimates[group_type] = (
            calculate_fairness_gaps(group_rates)
        )

    return point_estimates


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def run_bootstrap(groups, point_estimates):

    rng = np.random.default_rng(RANDOM_STATE)

    alpha = 1.0 - CONFIDENCE_LEVEL

    metric_names = [
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
        "Equalized_Odds_Difference",
    ]

    results = []

    for group_type, subgroup_list in groups.items():

        print(
            f"\nRunning bootstrap for {group_type}..."
        )

        number_of_groups = len(subgroup_list)

        bootstrap_results = {
            metric: np.full(
                (BOOTSTRAP_ITERATIONS, len(THRESHOLDS)),
                np.nan,
                dtype=np.float64,
            )
            for metric in metric_names
        }

        valid_iterations = 0

        for iteration in range(BOOTSTRAP_ITERATIONS):

            sampled_group_rates = []

            try:

                for name, y_true, probabilities in subgroup_list:

                    sample_indices = rng.integers(
                        0,
                        len(y_true),
                        size=len(y_true),
                    )

                    sampled_y = y_true[sample_indices]

                    sampled_probabilities = probabilities[
                        sample_indices
                    ]

                    rates = calculate_group_rates(
                        sampled_y,
                        sampled_probabilities,
                        THRESHOLDS,
                    )

                    sampled_group_rates.append(rates)

                sampled_group_rates = np.stack(
                    sampled_group_rates,
                    axis=1,
                )

                gaps = calculate_fairness_gaps(
                    sampled_group_rates
                )

                for metric in metric_names:

                    bootstrap_results[metric][
                        iteration
                    ] = gaps[metric]

                valid_iterations += 1

            except ValueError:
                # Skip an iteration if any resampled subgroup
                # contains only one target class.
                continue

            if (iteration + 1) % 100 == 0:

                print(
                    f"Completed {iteration + 1:,}/"
                    f"{BOOTSTRAP_ITERATIONS:,} iterations"
                )

        print(
            f"Valid bootstrap iterations: "
            f"{valid_iterations:,}/{BOOTSTRAP_ITERATIONS:,}"
        )

        if valid_iterations < BOOTSTRAP_ITERATIONS * 0.95:
            raise RuntimeError(
                f"Too many invalid bootstrap samples for {group_type}."
            )

        for metric in metric_names:

            values = bootstrap_results[metric][
                :valid_iterations
            ]

            lower_bounds = np.quantile(
                values,
                alpha / 2,
                axis=0,
            )

            upper_bounds = np.quantile(
                values,
                1 - alpha / 2,
                axis=0,
            )

            for index, threshold in enumerate(THRESHOLDS):

                results.append(
                    {
                        "Group_Type": group_type,
                        "Threshold": threshold,
                        "Metric": metric,
                        "Point_Estimate": point_estimates[
                            group_type
                        ][metric][index],
                        "Confidence_Level": CONFIDENCE_LEVEL,
                        "CI_Lower": lower_bounds[index],
                        "CI_Upper": upper_bounds[index],
                        "Bootstrap_Iterations": (
                            BOOTSTRAP_ITERATIONS
                        ),
                        "Valid_Bootstrap_Samples": (
                            valid_iterations
                        ),
                        "Random_State": RANDOM_STATE,
                    }
                )

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("THRESHOLD-WISE FAIRNESS BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 75)

    print(f"Thresholds: {THRESHOLDS.tolist()}")
    print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print(f"Random state: {RANDOM_STATE}")
    print("Data source: Validation predictions only")
    print("Independent test set: NOT USED")

    data = load_validation_data()

    groups = prepare_groups(data)

    print("\nCalculating point estimates...")

    point_estimates = calculate_point_estimates(groups)

    print("\nCalculating bootstrap confidence intervals...")

    results = run_bootstrap(
        groups,
        point_estimates,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    print("\n" + "=" * 75)
    print("BOOTSTRAP ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"Output: {OUTPUT_PATH}")
    print(f"Result shape: {results.shape}")
    print(f"Total confidence intervals: {len(results)}")

    print("\nResults by demographic group:")
    print(
        results.groupby("Group_Type").size()
    )

    print("\nConfidence interval report:")
    print(
        results.to_string(index=False)
    )

    print("\nMissing values:")
    print(results.isna().sum())

    expected_rows = (
        len(THRESHOLDS)
        * 2
        * 4
    )

    if len(results) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, "
            f"received {len(results)}."
        )

    if results.isna().any().any():
        raise ValueError(
            "Unexpected missing values in bootstrap report."
        )

    if not (
        results["CI_Lower"] <= results["Point_Estimate"]
    ).all():
        print(
            "\nWarning: Some point estimates fall below "
            "their bootstrap confidence intervals."
        )

    if not (
        results["Point_Estimate"] <= results["CI_Upper"]
    ).all():
        print(
            "Warning: Some point estimates exceed "
            "their bootstrap confidence intervals."
        )

    print("\nAll structural validation checks passed.")


if __name__ == "__main__":
    main()
