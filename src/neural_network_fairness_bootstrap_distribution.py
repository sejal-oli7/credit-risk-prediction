
"""
Neural Network Fairness Bootstrap Distribution Analysis

Examines the distribution of bootstrap fairness gap estimates
using validation predictions only.

Metrics:
- Demographic Parity Difference
- Equal Opportunity Difference
- False Positive Rate Difference
- Equalized Odds Difference

The independent test dataset is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew


ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    ROOT / "reports" / "neural_network_individual_predictions.csv"
)

DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"

OUTPUT_PATH = (
    ROOT / "reports" / "neural_network_fairness_bootstrap_distribution.csv"
)

THRESHOLD = 0.654183
BOOTSTRAP_ITERATIONS = 1000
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
    """Load predictions and match demographic records."""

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

    if not predictions["Predicted_Probability"].between(0, 1).all():
        raise ValueError("Invalid prediction probabilities.")

    if not predictions["Predicted_Class"].isin([0, 1]).all():
        raise ValueError("Invalid predicted classes.")

    print(f"Prediction records: {len(predictions):,}")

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

    results["Age_Years"] = -results["DAYS_BIRTH"] / 365.25

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError("Age group assignment failed.")

    print("Demographic matching successful.")

    return results


def calculate_group_rates(data):
    """Calculate selection rate, TPR and FPR for each group."""

    group_results = {}

    for group_name, group_data in data.groupby(
        "Bootstrap_Group",
        observed=True,
    ):
        if len(group_data) < MIN_GROUP_SIZE:
            continue

        y_true = group_data["Actual_Default"].to_numpy()
        y_pred = group_data["Predicted_Class"].to_numpy()

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))

        positives = tp + fn
        negatives = tn + fp

        group_results[group_name] = {
            "Selection_Rate": (tp + fp) / len(group_data),
            "TPR": tp / positives if positives > 0 else np.nan,
            "FPR": fp / negatives if negatives > 0 else np.nan,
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
        "Equalized_Odds_Difference": max(tpr_gap, fpr_gap),
    }


def bootstrap_group(data, group_type, rng):
    """Generate bootstrap distributions for one demographic."""

    print(f"\nAnalyzing {group_type}...")

    grouped = data.groupby(
        "Bootstrap_Group",
        observed=True,
    )

    group_arrays = {
        name: group.copy().reset_index(drop=True)
        for name, group in grouped
        if len(group) >= MIN_GROUP_SIZE
    }

    if len(group_arrays) < 2:
        raise ValueError(f"Insufficient groups for {group_type}.")

    original_rates = calculate_group_rates(data)
    original_metrics = calculate_gap_metrics(original_rates)

    if original_metrics is None:
        raise ValueError(f"Unable to calculate baseline for {group_type}.")

    bootstrap_values = {
        metric: []
        for metric in METRICS
    }

    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_groups = []

        for group_name, group_data in group_arrays.items():

            indices = rng.integers(
                0,
                len(group_data),
                size=len(group_data),
            )

            sampled = group_data.iloc[indices].copy()
            sampled["Bootstrap_Group"] = group_name

            sampled_groups.append(sampled)

        bootstrap_sample = pd.concat(
            sampled_groups,
            ignore_index=True,
        )

        group_rates = calculate_group_rates(bootstrap_sample)
        metrics = calculate_gap_metrics(group_rates)

        if metrics is None:
            continue

        for metric in METRICS:
            bootstrap_values[metric].append(metrics[metric])

        if (iteration + 1) % 200 == 0:
            print(
                f"  Completed {iteration + 1}/"
                f"{BOOTSTRAP_ITERATIONS}"
            )

    rows = []

    for metric in METRICS:

        values = np.asarray(
            bootstrap_values[metric],
            dtype=float,
        )

        if len(values) < BOOTSTRAP_ITERATIONS * 0.95:
            raise ValueError(
                f"Too many invalid bootstrap samples for {metric}."
            )

        rows.append({
            "Group_Type": group_type,
            "Metric": metric,
            "Point_Estimate": original_metrics[metric],
            "Bootstrap_Mean": np.mean(values),
            "Bootstrap_Median": np.median(values),
            "Bootstrap_Std": np.std(values, ddof=1),
            "Bootstrap_Min": np.min(values),
            "Bootstrap_Max": np.max(values),
            "Bootstrap_Skewness": skew(values, bias=False),
            "CI_Lower": np.quantile(values, 0.025),
            "CI_Upper": np.quantile(values, 0.975),
            "Bootstrap_Iterations": BOOTSTRAP_ITERATIONS,
            "Valid_Bootstrap_Samples": len(values),
            "Random_State": RANDOM_STATE,
        })

    return rows


def main():

    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP DISTRIBUTION ANALYSIS")
    print("=" * 75)

    print(f"Threshold: {THRESHOLD}")
    print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")
    print(f"Random state: {RANDOM_STATE}")

    results = load_validation_data()

    gender_data = results[
        results["CODE_GENDER"].isin(["F", "M"])
    ].copy()

    gender_data["Bootstrap_Group"] = gender_data["CODE_GENDER"]

    age_data = results.copy()
    age_data["Bootstrap_Group"] = age_data["Age_Group"].astype(str)

    rng = np.random.default_rng(RANDOM_STATE)

    all_rows = []

    all_rows.extend(
        bootstrap_group(gender_data, "Gender", rng)
    )

    all_rows.extend(
        bootstrap_group(age_data, "Age", rng)
    )

    output = pd.DataFrame(all_rows)

    output.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 75)
    print("BOOTSTRAP DISTRIBUTION SUMMARY")
    print("=" * 75)

    display_columns = [
        "Group_Type",
        "Metric",
        "Point_Estimate",
        "Bootstrap_Mean",
        "Bootstrap_Median",
        "Bootstrap_Std",
        "Bootstrap_Skewness",
        "CI_Lower",
        "CI_Upper",
    ]

    print(
        output[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_PATH}")

    print("\nDistribution analysis completed successfully.")


if __name__ == "__main__":
    main()
