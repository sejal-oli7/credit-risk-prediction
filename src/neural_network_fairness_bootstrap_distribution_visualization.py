
"""
Neural Network Fairness Bootstrap Distribution Visualization

Regenerates the bootstrap fairness estimates using the same
validation data, sampling procedure, and random seed.

Outputs:
- Individual bootstrap samples CSV
- Gender bootstrap distribution figure
- Age bootstrap distribution figure

The independent test dataset is never accessed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    ROOT / "reports" / "neural_network_individual_predictions.csv"
)

DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"

SAMPLES_PATH = (
    ROOT / "reports"
    / "neural_network_fairness_bootstrap_distribution_samples.csv"
)

FIGURES_DIR = ROOT / "reports" / "figures"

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

METRIC_LABELS = {
    "Demographic_Parity_Difference": "Demographic Parity",
    "Equal_Opportunity_Difference": "Equal Opportunity",
    "False_Positive_Rate_Difference": "False Positive Rate",
    "Equalized_Odds_Difference": "Equalized Odds",
}


def load_validation_data():
    """Load validation predictions and demographic information."""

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

    print(f"Validation predictions: {len(results):,}")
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
    """Calculate demographic fairness gaps."""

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


def generate_bootstrap_samples(data, group_type, rng):
    """Generate individual bootstrap fairness estimates."""

    print(f"\nGenerating {group_type} bootstrap samples...")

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

    for metric, values in bootstrap_values.items():
        if len(values) < BOOTSTRAP_ITERATIONS * 0.95:
            raise ValueError(
                f"Insufficient valid samples for {group_type}: {metric}"
            )

    return bootstrap_values


def plot_distributions(samples, summary, group_type, filename):
    """Create a four-panel bootstrap distribution figure."""

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10),
    )

    axes = axes.flatten()

    group_summary = summary[
        summary["Group_Type"] == group_type
    ].set_index("Metric")

    for ax, metric in zip(axes, METRICS):

        values = np.asarray(samples[metric], dtype=float)

        row = group_summary.loc[metric]

        ax.hist(
            values,
            bins=35,
            density=True,
            alpha=0.75,
            edgecolor="black",
        )

        ax.axvline(
            row["Point_Estimate"],
            linestyle="--",
            linewidth=2,
            label="Original point estimate",
        )

        ax.axvline(
            row["Bootstrap_Mean"],
            linestyle="-",
            linewidth=2,
            label="Bootstrap mean",
        )

        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("Fairness gap")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

        stats_text = (
            f"Mean: {row['Bootstrap_Mean']:.4f}\n"
            f"SD: {row['Bootstrap_Std']:.4f}\n"
            f"Skewness: {row['Bootstrap_Skewness']:.3f}"
        )

        ax.text(
            0.97,
            0.95,
            stats_text,
            transform=ax.transAxes,
            verticalalignment="top",
            horizontalalignment="right",
            fontsize=8,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "alpha": 0.8,
            },
        )

    fig.suptitle(
        f"{group_type} Fairness Bootstrap Distributions\n"
        f"{BOOTSTRAP_ITERATIONS} iterations | "
        f"95% percentile intervals | Threshold {THRESHOLD}",
        fontsize=14,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = FIGURES_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main():

    print("=" * 75)
    print("FAIRNESS BOOTSTRAP DISTRIBUTION VISUALIZATION")
    print("=" * 75)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = load_validation_data()

    gender_data = results[
        results["CODE_GENDER"].isin(["F", "M"])
    ].copy()

    gender_data["Bootstrap_Group"] = gender_data["CODE_GENDER"]

    age_data = results.copy()
    age_data["Bootstrap_Group"] = age_data["Age_Group"].astype(str)

    rng = np.random.default_rng(RANDOM_STATE)

    # Keep the same RNG sequence as the original distribution analysis:
    # Gender first, followed by Age.
    gender_samples = generate_bootstrap_samples(
        gender_data,
        "Gender",
        rng,
    )

    age_samples = generate_bootstrap_samples(
        age_data,
        "Age",
        rng,
    )

    all_samples = []

    for group_type, sample_dict in [
        ("Gender", gender_samples),
        ("Age", age_samples),
    ]:

        for iteration in range(BOOTSTRAP_ITERATIONS):

            row = {
                "Group_Type": group_type,
                "Bootstrap_Iteration": iteration + 1,
            }

            for metric in METRICS:
                row[metric] = sample_dict[metric][iteration]

            all_samples.append(row)

    samples_df = pd.DataFrame(all_samples)

    samples_df.to_csv(
        SAMPLES_PATH,
        index=False,
    )

    print(f"\nSaved bootstrap samples: {SAMPLES_PATH}")
    print(f"Bootstrap sample records: {len(samples_df):,}")

    summary = pd.read_csv(
        ROOT
        / "reports"
        / "neural_network_fairness_bootstrap_distribution.csv"
    )

    if len(summary) != 8:
        raise ValueError("Unexpected distribution summary structure.")

    plot_distributions(
        gender_samples,
        summary,
        "Gender",
        "neural_network_gender_bootstrap_distributions.png",
    )

    plot_distributions(
        age_samples,
        summary,
        "Age",
        "neural_network_age_bootstrap_distributions.png",
    )

    print("\nDistribution visualizations completed successfully.")


if __name__ == "__main__":
    main()
