
"""
Neural Network Fairness Confidence Interval Comparison.

Compares Gender and Age fairness confidence intervals and
estimates the bootstrap confidence interval of their differences.

Difference convention: Age - Gender.

Validation-derived bootstrap samples only.
No independent test-set usage.
"""

from pathlib import Path

import numpy as np
import pandas as pd


CI_PATH = Path(
    "reports/neural_network_fairness_bootstrap_ci.csv"
)

SAMPLES_PATH = Path(
    "reports/neural_network_fairness_bootstrap_distribution_samples.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_fairness_ci_comparison.csv"
)

METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]

EXPECTED_GROUPS = ["Gender", "Age"]
EXPECTED_ITERATIONS = 1000
CONFIDENCE_LEVEL = 0.95


def load_data():
    """Load and validate CI summaries and bootstrap samples."""

    ci_df = pd.read_csv(CI_PATH)
    samples_df = pd.read_csv(SAMPLES_PATH)

    required_ci = [
        "Group_Type",
        "Metric",
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "Confidence_Level",
        "Bootstrap_Iterations",
        "Valid_Bootstrap_Samples",
    ]

    required_samples = [
        "Group_Type",
        "Bootstrap_Iteration",
    ] + METRICS

    for column in required_ci:
        if column not in ci_df.columns:
            raise ValueError(f"Missing CI column: {column}")

    for column in required_samples:
        if column not in samples_df.columns:
            raise ValueError(f"Missing sample column: {column}")

    if ci_df[required_ci].isna().any().any():
        raise ValueError("Missing values in CI summary.")

    if samples_df[required_samples].isna().any().any():
        raise ValueError("Missing values in bootstrap samples.")

    for group in EXPECTED_GROUPS:
        group_ci = ci_df[ci_df["Group_Type"] == group]
        group_samples = samples_df[
            samples_df["Group_Type"] == group
        ]

        if len(group_ci) != len(METRICS):
            raise ValueError(f"Unexpected CI records for {group}.")

        if len(group_samples) != EXPECTED_ITERATIONS:
            raise ValueError(f"Unexpected sample count for {group}.")

        if group_samples["Bootstrap_Iteration"].nunique() != EXPECTED_ITERATIONS:
            raise ValueError(f"Invalid bootstrap iterations for {group}.")

    if not set(ci_df["Metric"]).issubset(METRICS):
        raise ValueError("Unexpected fairness metric in CI summary.")

    print("Data validation passed.")
    print(f"CI summary records: {len(ci_df)}")
    print(f"Bootstrap sample records: {len(samples_df)}")

    return ci_df, samples_df


def compare_intervals(ci_df):
    """Compare individual Gender and Age confidence intervals."""

    results = []

    for metric in METRICS:
        gender = ci_df[
            (ci_df["Group_Type"] == "Gender")
            & (ci_df["Metric"] == metric)
        ].iloc[0]

        age = ci_df[
            (ci_df["Group_Type"] == "Age")
            & (ci_df["Metric"] == metric)
        ].iloc[0]

        overlap_lower = max(
            gender["CI_Lower"],
            age["CI_Lower"]
        )

        overlap_upper = min(
            gender["CI_Upper"],
            age["CI_Upper"]
        )

        overlaps = overlap_lower <= overlap_upper

        overlap_width = (
            max(0.0, overlap_upper - overlap_lower)
        )

        results.append({
            "Metric": metric,
            "Gender_Point_Estimate": gender["Point_Estimate"],
            "Age_Point_Estimate": age["Point_Estimate"],
            "Point_Estimate_Difference_Age_Minus_Gender": (
                age["Point_Estimate"]
                - gender["Point_Estimate"]
            ),
            "Gender_CI_Lower": gender["CI_Lower"],
            "Gender_CI_Upper": gender["CI_Upper"],
            "Age_CI_Lower": age["CI_Lower"],
            "Age_CI_Upper": age["CI_Upper"],
            "CI_Overlap": overlaps,
            "CI_Overlap_Width": overlap_width,
            "CI_Overlap_Lower": (
                overlap_lower if overlaps else np.nan
            ),
            "CI_Overlap_Upper": (
                overlap_upper if overlaps else np.nan
            ),
        })

    return pd.DataFrame(results)


def calculate_difference_intervals(samples_df, results_df):
    """Calculate bootstrap CI for Age minus Gender differences."""

    for metric in METRICS:
        gender = (
            samples_df[samples_df["Group_Type"] == "Gender"]
            .sort_values("Bootstrap_Iteration")[metric]
            .to_numpy()
        )

        age = (
            samples_df[samples_df["Group_Type"] == "Age"]
            .sort_values("Bootstrap_Iteration")[metric]
            .to_numpy()
        )

        if len(gender) != len(age):
            raise ValueError(
                f"Unequal bootstrap sample counts for {metric}."
            )

        differences = age - gender

        lower = np.quantile(
            differences,
            (1 - CONFIDENCE_LEVEL) / 2
        )

        upper = np.quantile(
            differences,
            1 - (1 - CONFIDENCE_LEVEL) / 2
        )

        probability_positive = np.mean(differences > 0)
        probability_negative = np.mean(differences < 0)

        mask = results_df["Metric"] == metric

        results_df.loc[
            mask,
            "Bootstrap_Difference_Mean"
        ] = differences.mean()

        results_df.loc[
            mask,
            "Bootstrap_Difference_Median"
        ] = np.median(differences)

        results_df.loc[
            mask,
            "Difference_CI_Lower"
        ] = lower

        results_df.loc[
            mask,
            "Difference_CI_Upper"
        ] = upper

        results_df.loc[
            mask,
            "Difference_CI_Excludes_Zero"
        ] = (lower > 0 or upper < 0)

        results_df.loc[
            mask,
            "Bootstrap_Probability_Age_Greater"
        ] = probability_positive

        results_df.loc[
            mask,
            "Bootstrap_Probability_Age_Lower"
        ] = probability_negative

    return results_df


def print_results(results):
    """Print comparison results."""

    print("\n" + "=" * 85)
    print("GENDER VS AGE FAIRNESS CONFIDENCE INTERVAL COMPARISON")
    print("=" * 85)

    for _, row in results.iterrows():
        print(f"\n{row['Metric']}")
        print("-" * 65)

        print(
            f"Gender CI: "
            f"[{row['Gender_CI_Lower']:.6f}, "
            f"{row['Gender_CI_Upper']:.6f}]"
        )

        print(
            f"Age CI: "
            f"[{row['Age_CI_Lower']:.6f}, "
            f"{row['Age_CI_Upper']:.6f}]"
        )

        print(
            f"Intervals overlap: {row['CI_Overlap']}"
        )

        print(
            f"Point estimate difference (Age - Gender): "
            f"{row['Point_Estimate_Difference_Age_Minus_Gender']:.6f}"
        )

        print(
            f"Difference 95% bootstrap CI: "
            f"[{row['Difference_CI_Lower']:.6f}, "
            f"{row['Difference_CI_Upper']:.6f}]"
        )

        print(
            f"Difference CI excludes zero: "
            f"{row['Difference_CI_Excludes_Zero']}"
        )

        print(
            f"Bootstrap probability Age > Gender: "
            f"{row['Bootstrap_Probability_Age_Greater']:.4f}"
        )


def main():
    print("=" * 85)
    print("FAIRNESS CONFIDENCE INTERVAL COMPARISON")
    print("=" * 85)

    ci_df, samples_df = load_data()

    results = compare_intervals(ci_df)

    results = calculate_difference_intervals(
        samples_df,
        results
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print_results(results)

    print("\n" + "=" * 85)
    print("ANALYSIS COMPLETED")
    print("=" * 85)
    print(f"Saved report: {OUTPUT_PATH}")
    print(f"Metrics compared: {len(results)}")


if __name__ == "__main__":
    main()
