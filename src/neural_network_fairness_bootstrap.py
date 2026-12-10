
"""
Neural Network Fairness Bootstrap Confidence Intervals

Estimates 95% percentile bootstrap confidence intervals
for demographic fairness gaps using validation predictions.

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


ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    ROOT / "reports" / "neural_network_individual_predictions.csv"
)

DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"

OUTPUT_PATH = (
    ROOT / "reports" / "neural_network_fairness_bootstrap_ci.csv"
)

THRESHOLD = 0.654183

BOOTSTRAP_ITERATIONS = 1000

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

    print(f"Prediction records: {len(predictions):,}")

    required_prediction_columns = {
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    }

    missing = (
        required_prediction_columns
        - set(predictions.columns)
    )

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

     

    # Validate predicted classes independently.
    # Probabilities are rounded when saved to CSV, so reconstructing
    # classes from rounded values can create boundary mismatches.
    if not predictions["Predicted_Class"].isin([0, 1]).all():
        raise ValueError("Predicted classes must contain only 0 and 1.")

    print("Prediction probabilities and classes validated.")

    print("Loading demographic information...")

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

    print("Applicant matching and validation checks passed.")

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

        total = len(group_data)

        positives = tp + fn

        negatives = tn + fp

        selection_rate = (tp + fp) / total

        tpr = (
            tp / positives
            if positives > 0
            else np.nan
        )

        fpr = (
            fp / negatives
            if negatives > 0
            else np.nan
        )

        group_results[group_name] = {
            "Selection_Rate": selection_rate,
            "TPR": tpr,
            "FPR": fpr,
        }

    return pd.DataFrame.from_dict(
        group_results,
        orient="index",
    )


def calculate_gap_metrics(group_rates):
    """Calculate maximum-minus-minimum group disparities."""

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


def bootstrap_group(
    data,
    group_type,
    iterations,
    rng,
):
    """Bootstrap fairness gaps for one demographic."""

    print(f"\nBootstrapping {group_type}...")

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
        raise ValueError(
            f"Insufficient groups for {group_type}."
        )

    # Original point estimates.
    original_rates = calculate_group_rates(data)

    original_metrics = calculate_gap_metrics(
        original_rates
    )

    if original_metrics is None:
        raise ValueError(
            f"Unable to calculate baseline gaps for {group_type}."
        )

    # Bootstrap each demographic group independently.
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
                size=len(group_data),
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

        metrics = calculate_gap_metrics(
            group_rates
        )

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
            "Metric": metric,
            "Point_Estimate": original_metrics[metric],
            "Confidence_Level": CONFIDENCE_LEVEL,
            "CI_Lower": lower,
            "CI_Upper": upper,
            "Bootstrap_Iterations": iterations,
            "Valid_Bootstrap_Samples": len(values),
            "Random_State": RANDOM_STATE,
        })

    return rows


def main():

    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 75)

    print(f"Threshold: {THRESHOLD}")
    print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print(f"Random state: {RANDOM_STATE}")

    results = load_validation_data()

    # Gender analysis excludes unknown gender records,
    # matching the original fairness evaluation.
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

    all_rows.extend(
        bootstrap_group(
            gender_data,
            "Gender",
            BOOTSTRAP_ITERATIONS,
            rng,
        )
    )

    all_rows.extend(
        bootstrap_group(
            age_data,
            "Age",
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
    print("BOOTSTRAP RESULTS")
    print("=" * 75)

    print(
        output[
            [
                "Group_Type",
                "Metric",
                "Point_Estimate",
                "CI_Lower",
                "CI_Upper",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_PATH}")

    print("\nBootstrap analysis completed successfully.")


if __name__ == "__main__":
    main()
