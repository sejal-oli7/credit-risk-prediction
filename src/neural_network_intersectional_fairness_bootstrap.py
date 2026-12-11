
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_metrics.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_bootstrap.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_bootstrap_summary.csv"
)

BOOTSTRAP_ITERATIONS = 2000
RANDOM_STATE = 42
CONFIDENCE_LEVEL = 0.95

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

ELIGIBILITY_COLUMN = "Eligible_For_Fairness_Comparison"


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_input(df: pd.DataFrame) -> None:

    required_columns = [
        "Intersectional_Group",
        "Applicant_Count",
        "Actual_Default_Count",
        "Actual_Non_Default_Count",
        "True_Positives",
        "False_Negatives",
        "False_Positives",
        "True_Negatives",
        ELIGIBILITY_COLUMN
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df["Intersectional_Group"].duplicated().any():
        raise ValueError("Duplicate groups detected.")

    numeric_columns = [
        "Applicant_Count",
        "Actual_Default_Count",
        "Actual_Non_Default_Count",
        "True_Positives",
        "False_Negatives",
        "False_Positives",
        "True_Negatives"
    ]

    if df[numeric_columns].isna().any().any():
        raise ValueError("Missing numeric values detected.")

    if (df[numeric_columns] < 0).any().any():
        raise ValueError("Negative counts detected.")

    if not (
        df["True_Positives"] + df["False_Negatives"]
        == df["Actual_Default_Count"]
    ).all():
        raise ValueError("Positive class counts do not match.")

    if not (
        df["False_Positives"] + df["True_Negatives"]
        == df["Actual_Non_Default_Count"]
    ).all():
        raise ValueError("Negative class counts do not match.")

    if not (
        df["Actual_Default_Count"]
        + df["Actual_Non_Default_Count"]
        == df["Applicant_Count"]
    ).all():
        raise ValueError("Applicant counts do not match.")

    expected_eligibility = (
        (df["Applicant_Count"] >= MIN_GROUP_SIZE)
        & (df["Actual_Default_Count"] >= MIN_CLASS_COUNT)
        & (df["Actual_Non_Default_Count"] >= MIN_CLASS_COUNT)
    )

    if not np.array_equal(
        expected_eligibility.to_numpy(),
        df[ELIGIBILITY_COLUMN].astype(bool).to_numpy()
    ):
        raise ValueError("Eligibility flags are inconsistent.")

    eligible_count = int(
        df[ELIGIBILITY_COLUMN].astype(bool).sum()
    )

    if eligible_count < 2:
        raise ValueError(
            "At least two eligible groups are required."
        )

    print("Input validation passed.")
    print("Total groups:", len(df))
    print("Eligible groups:", eligible_count)
    print("Excluded groups:", len(df) - eligible_count)


# ============================================================
# FAIRNESS GAP CALCULATION
# ============================================================

def calculate_fairness_gaps(
    group_metrics: list[dict]
) -> dict:

    metrics = pd.DataFrame(group_metrics)

    tpr_gap = (
        metrics["TPR"].max()
        - metrics["TPR"].min()
    )

    fpr_gap = (
        metrics["FPR"].max()
        - metrics["FPR"].min()
    )

    selection_gap = (
        metrics["Selection_Rate"].max()
        - metrics["Selection_Rate"].min()
    )

    equalized_odds_gap = max(
        tpr_gap,
        fpr_gap
    )

    return {
        "Demographic_Parity_Difference": selection_gap,
        "Equal_Opportunity_Difference": tpr_gap,
        "False_Positive_Rate_Difference": fpr_gap,
        "Equalized_Odds_Difference": equalized_odds_gap
    }


# ============================================================
# BOOTSTRAP RESAMPLING
# ============================================================

def bootstrap_fairness(
    df: pd.DataFrame
) -> pd.DataFrame:

    rng = np.random.default_rng(RANDOM_STATE)

    eligible_df = df[
        df[ELIGIBILITY_COLUMN].astype(bool)
    ].copy()

    eligible_df = eligible_df.reset_index(drop=True)

    bootstrap_results = []

    print("\nStarting bootstrap analysis...")
    print("Iterations:", BOOTSTRAP_ITERATIONS)
    print("Random state:", RANDOM_STATE)

    for iteration in range(BOOTSTRAP_ITERATIONS):

        group_metrics = []

        for _, row in eligible_df.iterrows():

            positive_count = int(
                row["Actual_Default_Count"]
            )

            negative_count = int(
                row["Actual_Non_Default_Count"]
            )

            tp = int(row["True_Positives"])
            fn = int(row["False_Negatives"])

            fp = int(row["False_Positives"])
            tn = int(row["True_Negatives"])

            # Resample actual positive outcomes.
            positive_sample = rng.choice(
                np.array([1, 0]),
                size=positive_count,
                replace=True,
                p=[
                    tp / positive_count,
                    fn / positive_count
                ]
            )

            # Resample actual negative outcomes.
            negative_sample = rng.choice(
                np.array([1, 0]),
                size=negative_count,
                replace=True,
                p=[
                    fp / negative_count,
                    tn / negative_count
                ]
            )

            sampled_tp = int(
                np.sum(positive_sample == 1)
            )

            sampled_fn = int(
                np.sum(positive_sample == 0)
            )

            sampled_fp = int(
                np.sum(negative_sample == 1)
            )

            sampled_tn = int(
                np.sum(negative_sample == 0)
            )

            sampled_tpr = (
                sampled_tp / positive_count
            )

            sampled_fpr = (
                sampled_fp / negative_count
            )

            sampled_selection_rate = (
                sampled_tp + sampled_fp
            ) / (
                positive_count + negative_count
            )

            group_metrics.append({

                "Intersectional_Group": (
                    row["Intersectional_Group"]
                ),

                "TPR": sampled_tpr,
                "FPR": sampled_fpr,

                "Selection_Rate": (
                    sampled_selection_rate
                ),

                "True_Positives": sampled_tp,
                "False_Negatives": sampled_fn,
                "False_Positives": sampled_fp,
                "True_Negatives": sampled_tn
            })

        gaps = calculate_fairness_gaps(
            group_metrics
        )

        gaps["Bootstrap_Iteration"] = iteration + 1

        bootstrap_results.append(gaps)

        if (iteration + 1) % 250 == 0:
            print(
                f"Completed {iteration + 1}/"
                f"{BOOTSTRAP_ITERATIONS} iterations"
            )

    return pd.DataFrame(bootstrap_results)


# ============================================================
# CONFIDENCE INTERVAL SUMMARY
# ============================================================

def calculate_bootstrap_summary(
    bootstrap_df: pd.DataFrame
) -> pd.DataFrame:

    alpha = 1 - CONFIDENCE_LEVEL

    metric_columns = [
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
        "Equalized_Odds_Difference"
    ]

    results = []

    for metric in metric_columns:

        values = bootstrap_df[metric].to_numpy()

        results.append({

            "Metric": metric,

            "Bootstrap_Mean": np.mean(values),

            "Bootstrap_Std": np.std(
                values,
                ddof=1
            ),

            "Observed_Lower_95_CI": np.percentile(
                values,
                alpha / 2 * 100
            ),

            "Observed_Upper_95_CI": np.percentile(
                values,
                (1 - alpha / 2) * 100
            ),

            "Bootstrap_Iterations": len(values),

            "Confidence_Level": CONFIDENCE_LEVEL,

            "Method": "Percentile Bootstrap"
        })

    return pd.DataFrame(results)


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_outputs(
    bootstrap_df: pd.DataFrame,
    summary_df: pd.DataFrame
) -> None:

    if len(bootstrap_df) != BOOTSTRAP_ITERATIONS:
        raise ValueError(
            "Incorrect number of bootstrap iterations."
        )

    if bootstrap_df.isna().any().any():
        raise ValueError(
            "Missing values in bootstrap results."
        )

    if summary_df.isna().any().any():
        raise ValueError(
            "Missing values in bootstrap summary."
        )

    metric_columns = [
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
        "Equalized_Odds_Difference"
    ]

    for column in metric_columns:

        if (
            (bootstrap_df[column] < 0)
            | (bootstrap_df[column] > 1)
        ).any():

            raise ValueError(
                f"Invalid fairness gap values in {column}."
            )

    if not (
        bootstrap_df["Equalized_Odds_Difference"]
        + 1e-12
        >= bootstrap_df["Equal_Opportunity_Difference"]
    ).all():

        raise ValueError(
            "Equalized odds gap is smaller than TPR gap."
        )

    if not (
        bootstrap_df["Equalized_Odds_Difference"]
        + 1e-12
        >= bootstrap_df["False_Positive_Rate_Difference"]
    ).all():

        raise ValueError(
            "Equalized odds gap is smaller than FPR gap."
        )

    print("\nOutput validation passed.")
    print("Bootstrap iterations:", len(bootstrap_df))
    print("Summary metrics:", len(summary_df))


# ============================================================
# SAVE REPORTS
# ============================================================

def save_reports(
    bootstrap_df: pd.DataFrame,
    summary_df: pd.DataFrame
) -> None:

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bootstrap_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    summary_df.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False
    )

    print("\nSaved bootstrap results:")
    print(OUTPUT_PATH)

    print("\nSaved bootstrap summary:")
    print(SUMMARY_OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("INTERSECTIONAL FAIRNESS BOOTSTRAP ANALYSIS")
    print("=" * 85)

    print("\nLoading intersectional fairness metrics...")

    df = pd.read_csv(INPUT_PATH)

    validate_input(df)

    bootstrap_df = bootstrap_fairness(df)

    summary_df = calculate_bootstrap_summary(
        bootstrap_df
    )

    validate_outputs(
        bootstrap_df,
        summary_df
    )

    save_reports(
        bootstrap_df,
        summary_df
    )

    print("\n========== BOOTSTRAP CONFIDENCE INTERVALS ==========")

    print(
        summary_df.round(5).to_string(index=False)
    )

    print("\nIndependent test set: Not used.")

    print("\n" + "=" * 85)
    print("INTERSECTIONAL FAIRNESS BOOTSTRAP COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
