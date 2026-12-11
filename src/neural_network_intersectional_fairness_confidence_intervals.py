
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_metrics.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_fairness_confidence_intervals.csv"
)

FIGURE_DIR = Path("reports/figures")

CONFIDENCE_LEVEL = 0.95
Z_VALUE = 1.96

GROUP_COLUMN = "Intersectional_Group"


# ============================================================
# WILSON CONFIDENCE INTERVAL
# ============================================================

def wilson_interval(
    successes: int,
    total: int,
    z: float = Z_VALUE
) -> tuple[float, float]:

    if total <= 0:
        return np.nan, np.nan

    if successes < 0 or successes > total:
        raise ValueError(
            "Successes must be between zero and total."
        )

    proportion = successes / total

    denominator = 1 + (z**2 / total)

    center = (
        proportion + z**2 / (2 * total)
    ) / denominator

    margin = (
        z * np.sqrt(
            proportion * (1 - proportion) / total
            + z**2 / (4 * total**2)
        )
    ) / denominator

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    return lower, upper


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_input(df: pd.DataFrame) -> None:

    required_columns = [
        GROUP_COLUMN,
        "Applicant_Count",
        "Actual_Default_Count",
        "Actual_Non_Default_Count",
        "True_Positives",
        "False_Negatives",
        "False_Positives",
        "True_Negatives",
        "Eligible_For_Fairness_Comparison"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df[GROUP_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate intersectional groups detected."
        )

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
        raise ValueError(
            "Missing values found in required numeric columns."
        )

    for column in numeric_columns:
        if (df[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}."
            )

    if not (
        df["True_Positives"] + df["False_Negatives"]
        == df["Actual_Default_Count"]
    ).all():
        raise ValueError(
            "Positive class support does not match confusion matrix."
        )

    if not (
        df["False_Positives"] + df["True_Negatives"]
        == df["Actual_Non_Default_Count"]
    ).all():
        raise ValueError(
            "Negative class support does not match confusion matrix."
        )

    if not (
        df["Actual_Default_Count"]
        + df["Actual_Non_Default_Count"]
        == df["Applicant_Count"]
    ).all():
        raise ValueError(
            "Applicant counts do not match class support."
        )

    print("Input validation passed.")


# ============================================================
# CALCULATE CONFIDENCE INTERVALS
# ============================================================

def calculate_confidence_intervals(
    df: pd.DataFrame
) -> pd.DataFrame:

    results = []

    for _, row in df.iterrows():

        tpr_lower, tpr_upper = wilson_interval(
            int(row["True_Positives"]),
            int(row["Actual_Default_Count"])
        )

        fpr_lower, fpr_upper = wilson_interval(
            int(row["False_Positives"]),
            int(row["Actual_Non_Default_Count"])
        )

        results.append({

            "Intersectional_Group": row[GROUP_COLUMN],

            "Applicant_Count": int(
                row["Applicant_Count"]
            ),

            "Actual_Default_Count": int(
                row["Actual_Default_Count"]
            ),

            "Actual_Non_Default_Count": int(
                row["Actual_Non_Default_Count"]
            ),

            "True_Positive_Rate": (
                row["True_Positives"]
                / row["Actual_Default_Count"]
                if row["Actual_Default_Count"] > 0
                else np.nan
            ),

            "TPR_CI_Lower": tpr_lower,
            "TPR_CI_Upper": tpr_upper,

            "False_Positive_Rate": (
                row["False_Positives"]
                / row["Actual_Non_Default_Count"]
                if row["Actual_Non_Default_Count"] > 0
                else np.nan
            ),

            "FPR_CI_Lower": fpr_lower,
            "FPR_CI_Upper": fpr_upper,

            "Eligible_For_Fairness_Comparison": bool(
                row["Eligible_For_Fairness_Comparison"]
            )
        })

    result_df = pd.DataFrame(results)

    return result_df


# ============================================================
# SAVE CONFIDENCE INTERVAL REPORT
# ============================================================

def save_report(df: pd.DataFrame) -> None:

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nConfidence interval report saved:")
    print(OUTPUT_PATH)


# ============================================================
# PLOT CONFIDENCE INTERVALS
# ============================================================

def plot_confidence_intervals(
    df: pd.DataFrame,
    metric: str,
    lower_column: str,
    upper_column: str,
    title: str,
    filename: str
) -> None:

    plot_df = df.copy()

    plot_df = plot_df.sort_values(
        metric,
        ascending=True
    ).reset_index(drop=True)

    values = plot_df[metric].to_numpy()

    lower = plot_df[lower_column].to_numpy()
    upper = plot_df[upper_column].to_numpy()

    lower_errors = values - lower
    upper_errors = upper - values

    y_positions = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.errorbar(
        values,
        y_positions,
        xerr=np.vstack([
            lower_errors,
            upper_errors
        ]),
        fmt="o",
        capsize=4,
        markersize=6
    )

    ax.set_yticks(y_positions)

    ax.set_yticklabels(
        plot_df[GROUP_COLUMN]
    )

    ax.set_xlabel(
        "Rate (95% Wilson Confidence Interval)"
    )

    ax.set_ylabel(
        "Gender × Age Group"
    )

    ax.set_title(title)

    ax.set_xlim(0, 1)

    ax.set_xticks(
        np.arange(0, 1.01, 0.1)
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    fig.tight_layout()

    output_file = FIGURE_DIR / filename

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved: {output_file}")


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_output(df: pd.DataFrame) -> None:

    expected_groups = 12

    if len(df) != expected_groups:
        raise ValueError(
            f"Expected {expected_groups} groups, got {len(df)}."
        )

    if df[GROUP_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate groups found in output."
        )

    ci_columns = [
        "TPR_CI_Lower",
        "TPR_CI_Upper",
        "FPR_CI_Lower",
        "FPR_CI_Upper"
    ]

    if df[ci_columns].isna().any().any():
        raise ValueError(
            "Missing confidence interval values found."
        )

    for metric in ["TPR", "FPR"]:
        lower = df[f"{metric}_CI_Lower"]
        upper = df[f"{metric}_CI_Upper"]

        if ((lower < 0) | (upper > 1) | (lower > upper)).any():
            raise ValueError(
                f"Invalid {metric} confidence interval."
            )

    print("\nOutput validation passed.")
    print("Groups:", len(df))
    print("Duplicate rows:", df.duplicated().sum())
    print("Missing values:", df.isna().sum().sum())


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("INTERSECTIONAL FAIRNESS CONFIDENCE INTERVAL ANALYSIS")
    print("=" * 85)

    print("\nConfidence level:", CONFIDENCE_LEVEL)
    print("Method: Wilson score interval")
    print("Z-value:", Z_VALUE)

    print("\nLoading intersectional fairness metrics...")

    df = pd.read_csv(INPUT_PATH)

    print("Input records:", len(df))

    validate_input(df)

    print("\nCalculating Wilson confidence intervals...")

    results = calculate_confidence_intervals(df)

    validate_output(results)

    save_report(results)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nGenerating confidence interval visualizations...")

    plot_confidence_intervals(
        results,
        metric="True_Positive_Rate",
        lower_column="TPR_CI_Lower",
        upper_column="TPR_CI_Upper",
        title="Intersectional TPR with 95% Wilson Confidence Intervals",
        filename="neural_network_intersectional_tpr_confidence_intervals.png"
    )

    plot_confidence_intervals(
        results,
        metric="False_Positive_Rate",
        lower_column="FPR_CI_Lower",
        upper_column="FPR_CI_Upper",
        title="Intersectional FPR with 95% Wilson Confidence Intervals",
        filename="neural_network_intersectional_fpr_confidence_intervals.png"
    )

    print("\n========== CONFIDENCE INTERVAL SUMMARY ==========")

    display_columns = [
        GROUP_COLUMN,
        "True_Positive_Rate",
        "TPR_CI_Lower",
        "TPR_CI_Upper",
        "False_Positive_Rate",
        "FPR_CI_Lower",
        "FPR_CI_Upper",
        "Eligible_For_Fairness_Comparison"
    ]

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nIndependent test set: Not used.")

    print("\n" + "=" * 85)
    print("CONFIDENCE INTERVAL ANALYSIS COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
