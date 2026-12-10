

"""
Neural Network Fairness Equalized Odds Component Dominance Analysis.

Examines whether Equal Opportunity Difference (TPR gap) or
False Positive Rate Difference (FPR gap) determines the
Equalized Odds Difference across bootstrap samples.

Validation bootstrap samples only.
"""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_fairness_bootstrap_distribution_samples.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_fairness_equalized_odds_dominance.csv"
)

EXPECTED_GROUPS = ["Gender", "Age"]
EXPECTED_ITERATIONS = 1000

TPR_GAP = "Equal_Opportunity_Difference"
FPR_GAP = "False_Positive_Rate_Difference"
EO_GAP = "Equalized_Odds_Difference"

TOLERANCE = 1e-10


def load_and_validate_data():
    """Load and validate bootstrap estimates."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    required = [
        "Group_Type",
        "Bootstrap_Iteration",
        TPR_GAP,
        FPR_GAP,
        EO_GAP,
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(df[[TPR_GAP, FPR_GAP, EO_GAP]].to_numpy()).all():
        raise ValueError("Non-finite values detected.")

    for group in EXPECTED_GROUPS:
        group_df = df[df["Group_Type"] == group]

        if len(group_df) != EXPECTED_ITERATIONS:
            raise ValueError(
                f"{group}: expected {EXPECTED_ITERATIONS} samples, "
                f"found {len(group_df)}."
            )

        if group_df["Bootstrap_Iteration"].nunique() != EXPECTED_ITERATIONS:
            raise ValueError(f"{group}: duplicate or missing iterations.")

    calculated_eo = np.maximum(df[TPR_GAP], df[FPR_GAP])

    if not np.allclose(
        calculated_eo,
        df[EO_GAP],
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            "Equalized Odds values do not match max(TPR gap, FPR gap)."
        )

    print("Data validation passed.")
    print(f"Total bootstrap samples: {len(df):,}")

    return df


def analyze_group(group_df, group_name):
    """Calculate component dominance statistics."""

    tpr = group_df[TPR_GAP].to_numpy()
    fpr = group_df[FPR_GAP].to_numpy()

    difference = tpr - fpr

    tpr_dominant = difference > TOLERANCE
    fpr_dominant = difference < -TOLERANCE
    tied = np.abs(difference) <= TOLERANCE

    total = len(group_df)

    tpr_count = int(tpr_dominant.sum())
    fpr_count = int(fpr_dominant.sum())
    tie_count = int(tied.sum())

    summary = {
        "Group_Type": group_name,
        "Bootstrap_Samples": total,

        "Equal_Opportunity_Dominant_Count": tpr_count,
        "Equal_Opportunity_Dominant_Percentage": (
            tpr_count / total * 100
        ),

        "False_Positive_Rate_Dominant_Count": fpr_count,
        "False_Positive_Rate_Dominant_Percentage": (
            fpr_count / total * 100
        ),

        "Tied_Count": tie_count,
        "Tied_Percentage": tie_count / total * 100,

        "Mean_TPR_Minus_FPR_Gap": difference.mean(),
        "Median_TPR_Minus_FPR_Gap": np.median(difference),
        "Std_TPR_Minus_FPR_Gap": difference.std(ddof=1),

        "Minimum_Gap_Difference": difference.min(),
        "Maximum_Gap_Difference": difference.max(),
    }

    print(f"\n{group_name.upper()} DOMINANCE")
    print("-" * 60)
    print(
        f"Equal Opportunity dominant: "
        f"{tpr_count} ({summary['Equal_Opportunity_Dominant_Percentage']:.2f}%)"
    )
    print(
        f"False Positive Rate dominant: "
        f"{fpr_count} ({summary['False_Positive_Rate_Dominant_Percentage']:.2f}%)"
    )
    print(
        f"Tied: {tie_count} ({summary['Tied_Percentage']:.2f}%)"
    )
    print(
        f"Mean TPR-FPR gap difference: "
        f"{summary['Mean_TPR_Minus_FPR_Gap']:.6f}"
    )

    return summary


def main():
    print("=" * 75)
    print("EQUALIZED ODDS COMPONENT DOMINANCE ANALYSIS")
    print("=" * 75)

    df = load_and_validate_data()

    results = []

    for group in EXPECTED_GROUPS:
        group_df = df[df["Group_Type"] == group]

        results.append(
            analyze_group(group_df, group)
        )

    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print("=" * 75)
    print(f"Saved report: {OUTPUT_PATH}")
    print(f"Summary records: {len(results_df)}")


if __name__ == "__main__":
    main()
