
"""Analyze how demographic fairness metrics change across classification thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_fairness_threshold_bootstrap_ci.csv"
)
OUTPUT_PATH = Path(
    "reports/neural_network_fairness_metric_sensitivity.csv"
)

EXPECTED_GROUPS = ["Gender", "Age"]
EXPECTED_METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]

EXPECTED_THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.654183,
    0.70,
    0.80,
]


def load_data():
    """Load and validate existing threshold-wise bootstrap results."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input report not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Group_Type",
        "Threshold",
        "Metric",
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "Bootstrap_Iterations",
        "Valid_Bootstrap_Samples",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Input contains missing required values.")

    if df.duplicated(
        subset=["Group_Type", "Threshold", "Metric"]
    ).any():
        raise ValueError("Duplicate group-threshold-metric records found.")

    if set(df["Group_Type"]) != set(EXPECTED_GROUPS):
        raise ValueError("Unexpected demographic groups.")

    if set(df["Metric"]) != set(EXPECTED_METRICS):
        raise ValueError("Unexpected fairness metrics.")

    actual_thresholds = sorted(df["Threshold"].unique())

    if not np.allclose(
        actual_thresholds,
        EXPECTED_THRESHOLDS,
        atol=1e-6,
    ):
        raise ValueError("Unexpected threshold configuration.")

    expected_records = (
        len(EXPECTED_GROUPS)
        * len(EXPECTED_METRICS)
        * len(EXPECTED_THRESHOLDS)
    )

    if len(df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, got {len(df)}."
        )

    if not (
        df["Valid_Bootstrap_Samples"]
        == df["Bootstrap_Iterations"]
    ).all():
        raise ValueError("Some bootstrap configurations have invalid samples.")

    if (df["CI_Upper"] < df["CI_Lower"]).any():
        raise ValueError("Invalid confidence interval bounds.")

    df["CI_Width"] = df["CI_Upper"] - df["CI_Lower"]

    return df.sort_values(
        ["Group_Type", "Metric", "Threshold"]
    ).reset_index(drop=True)


def classify_trend(values):
    """Describe whether values increase, decrease, or fluctuate."""

    differences = np.diff(values)
    tolerance = 1e-10

    if np.all(differences >= -tolerance):
        return "Non-decreasing"

    if np.all(differences <= tolerance):
        return "Non-increasing"

    return "Non-monotonic"


def calculate_sensitivity(df):
    """Calculate threshold sensitivity for every group and metric."""

    results = []

    for group in EXPECTED_GROUPS:
        for metric in EXPECTED_METRICS:

            subset = df[
                (df["Group_Type"] == group)
                & (df["Metric"] == metric)
            ].sort_values("Threshold")

            thresholds = subset["Threshold"].to_numpy(dtype=float)
            estimates = subset["Point_Estimate"].to_numpy(dtype=float)
            ci_widths = subset["CI_Width"].to_numpy(dtype=float)

            min_index = int(np.argmin(estimates))
            max_index = int(np.argmax(estimates))

            slope = float(
                np.polyfit(thresholds, estimates, deg=1)[0]
            )

            correlation = float(
                np.corrcoef(thresholds, estimates)[0, 1]
            )

            first_estimate = estimates[0]
            last_estimate = estimates[-1]

            if abs(first_estimate) > 1e-12:
                percentage_change = (
                    (last_estimate - first_estimate)
                    / abs(first_estimate)
                ) * 100
            else:
                percentage_change = np.nan

            results.append({
                "Group_Type": group,
                "Metric": metric,
                "Number_of_Thresholds": len(thresholds),
                "Minimum_Gap": estimates[min_index],
                "Minimum_Gap_Threshold": thresholds[min_index],
                "Maximum_Gap": estimates[max_index],
                "Maximum_Gap_Threshold": thresholds[max_index],
                "Gap_Range": estimates[max_index] - estimates[min_index],
                "First_Threshold_Gap": first_estimate,
                "Last_Threshold_Gap": last_estimate,
                "Percentage_Change_First_to_Last": percentage_change,
                "Linear_Trend_Slope": slope,
                "Threshold_Gap_Pearson_Correlation": correlation,
                "Trend_Direction": classify_trend(estimates),
                "Mean_CI_Width": float(np.mean(ci_widths)),
                "Minimum_CI_Width": float(np.min(ci_widths)),
                "Maximum_CI_Width": float(np.max(ci_widths)),
            })

    return pd.DataFrame(results)


def main():
    print("=" * 85)
    print("NEURAL NETWORK FAIRNESS METRIC SENSITIVITY ANALYSIS")
    print("=" * 85)

    df = load_data()

    print("Input validation passed.")
    print(f"Input records: {len(df)}")
    print(f"Groups: {EXPECTED_GROUPS}")
    print(f"Metrics: {len(EXPECTED_METRICS)}")
    print(f"Thresholds: {EXPECTED_THRESHOLDS}")

    results = calculate_sensitivity(df)

    print("\n" + "=" * 85)
    print("THRESHOLD SENSITIVITY RESULTS")
    print("=" * 85)

    for _, row in results.iterrows():
        print(f"\nGroup: {row['Group_Type']}")
        print(f"Metric: {row['Metric']}")
        print(f"Minimum gap: {row['Minimum_Gap']:.6f}")
        print(
            f"Minimum gap threshold: "
            f"{row['Minimum_Gap_Threshold']:.6f}"
        )
        print(f"Maximum gap: {row['Maximum_Gap']:.6f}")
        print(
            f"Maximum gap threshold: "
            f"{row['Maximum_Gap_Threshold']:.6f}"
        )
        print(f"Gap range: {row['Gap_Range']:.6f}")
        print(f"Trend direction: {row['Trend_Direction']}")
        print(
            "Threshold-gap Pearson correlation: "
            f"{row['Threshold_Gap_Pearson_Correlation']:.4f}"
        )
        print(
            f"Linear trend slope: "
            f"{row['Linear_Trend_Slope']:.6f}"
        )
        print(
            f"Mean 95% CI width: {row['Mean_CI_Width']:.6f}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 85)
    print("ANALYSIS COMPLETED")
    print("=" * 85)
    print(f"Saved report: {OUTPUT_PATH}")
    print(f"Analysis records: {len(results)}")


if __name__ == "__main__":
    main()
