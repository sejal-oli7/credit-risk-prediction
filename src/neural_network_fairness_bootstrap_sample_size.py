
"""
Neural Network Fairness Bootstrap Sample-Size Analysis

Investigates how bootstrap replicate sample size affects
95% percentile confidence intervals for demographic fairness gaps.

Uses validation predictions only. The independent test dataset
is never accessed.

Sampling:
- 25%, 50%, 75%, and 100% of each demographic group.
- Sampling with replacement within each demographic group.
- 1,000 bootstrap iterations per configuration.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    ROOT / "reports" / "neural_network_individual_predictions.csv"
)

DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"

OUTPUT_PATH = (
    ROOT / "reports"
    / "neural_network_fairness_bootstrap_sample_size.csv"
)

THRESHOLD = 0.654183

BOOTSTRAP_ITERATIONS = 1000

SAMPLE_FRACTIONS = [0.25, 0.50, 0.75, 1.00]

CONFIDENCE_LEVEL = 0.95

RANDOM_STATE = 42

MIN_GROUP_SIZE = 100

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]


def load_validation_data():
    """Load validation predictions and match demographic records."""

    print("Loading validation predictions...")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_columns = {
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    }

    missing = required_columns - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if not predictions["Predicted_Probability"].between(
        0, 1
    ).all():
        raise ValueError("Invalid prediction probabilities.")

    if not predictions["Predicted_Class"].isin([0, 1]).all():
        raise ValueError("Predicted classes must contain only 0 and 1.")

    demographics = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
    )

    if results["TARGET"].isna().any():
        raise ValueError("Missing demographic matches.")

    if not np.array_equal(
        results["Actual_Default"].to_numpy(),
        results["TARGET"].to_numpy(),
    ):
        raise ValueError("Target alignment failed.")

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError("Age group assignment failed.")

    print(f"Validation records: {len(results):,}")
    print("Applicant matching and validation checks passed.")

    return results


def calculate_group_rates(data):
    """Calculate selection rate, TPR, and FPR for each group."""

    group_results = {}

    for group_name, group_data in data.groupby(
        "Bootstrap_Group",
        observed=True,
    ):

        y_true = group_data["Actual_Default"].to_numpy()
        y_pred = group_data["Predicted_Class"].to_numpy()

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))

        total = len(group_data)

        positives = tp + fn
        negatives = tn + fp

        group_results[group_name] = {
            "Selection_Rate": (tp + fp) / total,
            "TPR": (
                tp / positives
                if positives > 0
                else np.nan
            ),
            "FPR": (
                fp / negatives
                if negatives > 0
                else np.nan
            ),
        }

    return pd.DataFrame.from_dict(
        group_results,
        orient="index",
    )


def calculate_gap_metrics(group_rates):
    """Calculate maximum-minus-minimum demographic disparities."""

    selection = group_rates["Selection_Rate"].dropna()
    tpr = group_rates["TPR"].dropna()
    fpr = group_rates["FPR"].dropna()

    if len(selection) < 2 or len(tpr) < 2 or len(fpr) < 2:
        return None

    dp_gap = selection.max() - selection.min()
    tpr_gap = tpr.max() - tpr.min()
    fpr_gap = fpr.max() - fpr.min()

    return {
        "Demographic_Parity_Difference": dp_gap,
        "Equal_Opportunity_Difference": tpr_gap,
        "False_Positive_Rate_Difference": fpr_gap,
        "Equalized_Odds_Difference": max(
            tpr_gap,
            fpr_gap,
        ),
    }


def calculate_sample_sizes(group_arrays, fraction):
    """Determine the sample size for every demographic group."""

    sample_sizes = {}

    for group_name, group_data in group_arrays.items():

        original_size = len(group_data)

        sample_size = max(
            1,
            int(round(original_size * fraction)),
        )

        sample_sizes[group_name] = sample_size

    return sample_sizes


def bootstrap_sample_size(
    data,
    group_type,
    fraction,
    iterations,
    rng,
):
    """Estimate fairness confidence intervals at one sample size."""

    print(
        f"\n{group_type}: "
        f"{fraction:.0%} bootstrap sample size"
    )

    group_arrays = {
        name: group.copy().reset_index(drop=True)
        for name, group in data.groupby(
            "Bootstrap_Group",
            observed=True,
        )
        if len(group) >= MIN_GROUP_SIZE
    }

    if len(group_arrays) < 2:
        raise ValueError(
            f"Insufficient demographic groups for {group_type}."
        )

    original_rates = calculate_group_rates(data)

    original_metrics = calculate_gap_metrics(
        original_rates
    )

    if original_metrics is None:
        raise ValueError(
            f"Unable to calculate baseline metrics for {group_type}."
        )

    sample_sizes = calculate_sample_sizes(
        group_arrays,
        fraction,
    )

    total_sample_size = sum(sample_sizes.values())

    print(f"Total bootstrap sample size: {total_sample_size:,}")

    for group_name, sample_size in sample_sizes.items():
        print(
            f"  {group_name}: "
            f"{sample_size:,} observations"
        )

    bootstrap_values = {
        metric: []
        for metric in METRICS
    }

    for iteration in range(iterations):

        sampled_groups = []

        for group_name, group_data in group_arrays.items():

            indices = rng.integers(
                0,
                len(group_data),
                size=sample_sizes[group_name],
            )

            sampled = group_data.iloc[indices].copy()

            sampled["Bootstrap_Group"] = group_name

            sampled_groups.append(sampled)

        bootstrap_sample = pd.concat(
            sampled_groups,
            ignore_index=True,
        )

        group_rates = calculate_group_rates(
            bootstrap_sample
        )

        metrics = calculate_gap_metrics(group_rates)

        if metrics is None:
            continue

        for metric in METRICS:
            bootstrap_values[metric].append(
                metrics[metric]
            )

        if (iteration + 1) % 200 == 0:
            print(
                f"  Completed {iteration + 1}/{iterations}"
            )

    rows = []

    alpha = 1 - CONFIDENCE_LEVEL

    for metric in METRICS:

        values = np.asarray(
            bootstrap_values[metric],
            dtype=float,
        )

        if len(values) < iterations * 0.95:
            raise ValueError(
                f"Too many invalid bootstrap samples for {metric}."
            )

        lower = np.quantile(
            values,
            alpha / 2,
        )

        upper = np.quantile(
            values,
            1 - alpha / 2,
        )

        rows.append({
            "Group_Type": group_type,
            "Sample_Fraction": fraction,
            "Metric": metric,
            "Point_Estimate": original_metrics[metric],
            "Confidence_Level": CONFIDENCE_LEVEL,
            "CI_Lower": lower,
            "CI_Upper": upper,
            "CI_Width": upper - lower,
            "Bootstrap_Sample_Size": total_sample_size,
            "Bootstrap_Iterations": iterations,
            "Valid_Bootstrap_Samples": len(values),
            "Random_State": RANDOM_STATE,
        })

    return rows


def main():

    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP SAMPLE-SIZE ANALYSIS")
    print("=" * 75)

    print(f"Threshold: {THRESHOLD}")
    print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")
    print(f"Sample fractions: {SAMPLE_FRACTIONS}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print(f"Random state: {RANDOM_STATE}")

    results = load_validation_data()

    gender_data = results[
        results["CODE_GENDER"].isin(["F", "M"])
    ].copy()

    gender_data["Bootstrap_Group"] = (
        gender_data["CODE_GENDER"]
    )

    age_data = results.copy()

    age_data["Bootstrap_Group"] = (
        age_data["Age_Group"].astype(str)
    )

    rng = np.random.default_rng(RANDOM_STATE)

    all_rows = []

    for group_type, group_data in [
        ("Gender", gender_data),
        ("Age", age_data),
    ]:

        for fraction in SAMPLE_FRACTIONS:

            all_rows.extend(
                bootstrap_sample_size(
                    group_data,
                    group_type,
                    fraction,
                    BOOTSTRAP_ITERATIONS,
                    rng,
                )
            )

    output = pd.DataFrame(all_rows)

    output.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 75)
    print("BOOTSTRAP SAMPLE-SIZE RESULTS")
    print("=" * 75)

    print(
        output[
            [
                "Group_Type",
                "Sample_Fraction",
                "Metric",
                "CI_Width",
                "Bootstrap_Sample_Size",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_PATH}")

    print("\nSample-size analysis completed successfully.")


if __name__ == "__main__":
    main()
