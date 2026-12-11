
"""Analyze false-positive and false-negative burden by intersectional group."""

from pathlib import Path

import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_intersectional_error_analysis.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_error_burden.csv"
)


def main():

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Intersectional_Group",
        "Applicant_Count",
        "False_Positives",
        "False_Negatives",
        "Eligible_For_Fairness_Comparison",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Missing required columns.")

    eligible = df[
        df["Eligible_For_Fairness_Comparison"]
    ].copy()

    if eligible.empty:
        raise ValueError("No eligible groups found.")

    eligible["Total_Error_Count"] = (
        eligible["False_Positives"]
        + eligible["False_Negatives"]
    )

    total_fp = eligible["False_Positives"].sum()
    total_fn = eligible["False_Negatives"].sum()
    total_errors = eligible["Total_Error_Count"].sum()

    eligible["FP_Share_Percent"] = (
        eligible["False_Positives"] / total_fp * 100
    )

    eligible["FN_Share_Percent"] = (
        eligible["False_Negatives"] / total_fn * 100
    )

    eligible["Total_Error_Share_Percent"] = (
        eligible["Total_Error_Count"] / total_errors * 100
    )

    eligible["False_Positive_Burden_Rank"] = (
        eligible["False_Positives"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    eligible["False_Negative_Burden_Rank"] = (
        eligible["False_Negatives"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    eligible["Total_Error_Burden_Rank"] = (
        eligible["Total_Error_Count"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    eligible.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("Eligible groups:", len(eligible))
    print("Total false positives:", total_fp)
    print("Total false negatives:", total_fn)
    print("Total classification errors:", total_errors)

    print("\nTop five groups by total error burden:")

    print(
        eligible.sort_values(
            "Total_Error_Burden_Rank"
        )[
            [
                "Intersectional_Group",
                "False_Positives",
                "False_Negatives",
                "Total_Error_Count",
                "Total_Error_Share_Percent",
                "Total_Error_Burden_Rank",
            ]
        ].head(5).to_string(index=False)
    )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
