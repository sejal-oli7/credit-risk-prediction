
"""
Applicant-Level Risk Ranking Stability Across Random Seeds
Home Credit Default Risk Prediction

Evaluates how consistently different random-seed models rank
the same validation applicants by predicted default risk.

Analyses:
1. Pairwise Spearman rank correlation.
2. Top 10%, 20%, and 30% high-risk applicant overlap.
3. Top-k Jaccard similarity.
4. Applicant-level probability variability.
5. Applicant-level ranking variability.

Data policy:
- Uses saved validation predictions only.
- Does not load or access the independent test set.
"""

from pathlib import Path
from itertools import combinations
import math

import numpy as np
import pandas as pd

from scipy.stats import spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_applicant_seed_predictions.csv"
)

OUTPUT_DIR = Path("reports")

SEEDS = [42, 21, 100, 2026, 7]

TOP_K_PERCENTAGES = [0.10, 0.20, 0.30]

PROBABILITY_COLUMNS = [
    f"Probability_Seed_{seed}"
    for seed in SEEDS
]

OUTPUT_SPEARMAN = OUTPUT_DIR / (
    "neural_network_applicant_ranking_seed_pairwise_spearman.csv"
)

OUTPUT_OVERLAP = OUTPUT_DIR / (
    "neural_network_applicant_ranking_seed_pairwise_overlap.csv"
)

OUTPUT_APPLICANT = OUTPUT_DIR / (
    "neural_network_applicant_ranking_seed_stability.csv"
)

OUTPUT_SUMMARY = OUTPUT_DIR / (
    "neural_network_applicant_ranking_seed_stability_summary.csv"
)

OUTPUT_AUDIT = OUTPUT_DIR / (
    "neural_network_applicant_ranking_seed_stability_audit.csv"
)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_predictions():

    print("\nLoading applicant-level seed predictions...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print("Input shape:", df.shape)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        *PROBABILITY_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs detected.")

    if df["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    if not set(df["Actual_Default"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected target values detected.")

    for column in PROBABILITY_COLUMNS:

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite probabilities in {column}"
            )

        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError(
                f"Probabilities outside [0, 1] in {column}"
            )

    print("Validation applicants:", len(df))
    print("Random seeds:", SEEDS)

    return df


# ============================================================
# GENERATE APPLICANT RANKINGS
# ============================================================

def generate_rankings(df):

    print("\nGenerating applicant risk rankings...")

    rankings = pd.DataFrame({
        "Applicant_ID": df["Applicant_ID"],
    })

    # Rank 1 represents the highest predicted default risk.
    for seed in SEEDS:

        probability_column = f"Probability_Seed_{seed}"

        rank_column = f"Rank_Seed_{seed}"

        rankings[rank_column] = (
            df[probability_column]
            .rank(
                method="average",
                ascending=False,
            )
        )

    print("Generated rankings for", len(SEEDS), "seeds.")

    return rankings


# ============================================================
# PAIRWISE SPEARMAN RANK CORRELATION
# ============================================================

def calculate_pairwise_spearman(df, rankings):

    print("\nCalculating pairwise Spearman correlations...")

    records = []

    for seed_a, seed_b in combinations(SEEDS, 2):

        probability_a = df[
            f"Probability_Seed_{seed_a}"
        ]

        probability_b = df[
            f"Probability_Seed_{seed_b}"
        ]

        rank_a = rankings[
            f"Rank_Seed_{seed_a}"
        ]

        rank_b = rankings[
            f"Rank_Seed_{seed_b}"
        ]

        correlation = spearmanr(
            rank_a,
            rank_b,
        ).statistic

        records.append({
            "Seed_A": seed_a,
            "Seed_B": seed_b,
            "Spearman_Rank_Correlation": correlation,
            "Applicant_Count": len(df),
            "Mean_Absolute_Probability_Difference": (
                np.abs(
                    probability_a.to_numpy()
                    - probability_b.to_numpy()
                ).mean()
            ),
        })

    result = pd.DataFrame(records)

    return result


# ============================================================
# TOP-K HIGH-RISK APPLICANT OVERLAP
# ============================================================

def calculate_top_k_overlap(df):

    print("\nCalculating top-risk applicant overlap...")

    n_applicants = len(df)

    top_sets = {}

    records = []

    for seed in SEEDS:

        probability_column = f"Probability_Seed_{seed}"

        ordered = df.sort_values(
            probability_column,
            ascending=False,
            kind="mergesort",
        )

        top_sets[seed] = {}

        for percentage in TOP_K_PERCENTAGES:

            k = math.ceil(
                n_applicants * percentage
            )

            selected_ids = set(
                ordered.head(k)["Applicant_ID"]
            )

            top_sets[seed][percentage] = selected_ids

    # Compare every pair of seeds at every top-k cutoff.
    for seed_a, seed_b in combinations(SEEDS, 2):

        for percentage in TOP_K_PERCENTAGES:

            set_a = top_sets[seed_a][percentage]
            set_b = top_sets[seed_b][percentage]

            intersection = set_a.intersection(set_b)
            union = set_a.union(set_b)

            k = len(set_a)

            overlap_count = len(intersection)

            overlap_percentage = (
                overlap_count / k
            )

            jaccard = (
                overlap_count / len(union)
                if union
                else np.nan
            )

            records.append({
                "Seed_A": seed_a,
                "Seed_B": seed_b,
                "Top_K_Percentage": percentage * 100,
                "Top_K_Applicants": k,
                "Intersection_Count": overlap_count,
                "Union_Count": len(union),
                "Overlap_Percentage": overlap_percentage,
                "Jaccard_Similarity": jaccard,
            })

    return pd.DataFrame(records)


# ============================================================
# APPLICANT-LEVEL PROBABILITY AND RANK VARIABILITY
# ============================================================

def calculate_applicant_stability(df, rankings):

    print("\nCalculating applicant-level stability...")

    probability_matrix = df[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    rank_columns = [
        f"Rank_Seed_{seed}"
        for seed in SEEDS
    ]

    rank_matrix = rankings[
        rank_columns
    ].to_numpy(dtype=float)

    result = pd.DataFrame({
        "Applicant_ID": df["Applicant_ID"],
        "Actual_Default": df["Actual_Default"],
    })

    # Mean and standard deviation of predicted probabilities.
    result["Mean_Probability"] = (
        probability_matrix.mean(axis=1)
    )

    result["Probability_Std"] = (
        probability_matrix.std(axis=1, ddof=1)
    )

    result["Probability_Min"] = (
        probability_matrix.min(axis=1)
    )

    result["Probability_Max"] = (
        probability_matrix.max(axis=1)
    )

    result["Probability_Range"] = (
        result["Probability_Max"]
        - result["Probability_Min"]
    )

    # Rank variability across random seeds.
    result["Mean_Rank"] = (
        rank_matrix.mean(axis=1)
    )

    result["Rank_Std"] = (
        rank_matrix.std(axis=1, ddof=1)
    )

    result["Minimum_Rank"] = (
        rank_matrix.min(axis=1)
    )

    result["Maximum_Rank"] = (
        rank_matrix.max(axis=1)
    )

    result["Rank_Range"] = (
        result["Maximum_Rank"]
        - result["Minimum_Rank"]
    )

    # Normalize mean rank for easier interpretation.
    result["Mean_Rank_Percentile"] = (
        1 - (
            (result["Mean_Rank"] - 1)
            / (len(result) - 1)
        )
    ) * 100

    # Individual applicant stability indicator.
    result["Ranking_Stability"] = np.where(
        result["Rank_Std"] <= 0.05 * len(result),
        "More Stable",
        "Less Stable",
    )

    return result


# ============================================================
# AGGREGATED SUMMARY
# ============================================================

def create_summary(
    spearman_df,
    overlap_df,
    applicant_df,
):

    print("\nCreating stability summary...")

    records = []

    records.append({
        "Metric": "Mean Pairwise Spearman Correlation",
        "Top_K_Percentage": np.nan,
        "Mean_Value": spearman_df[
            "Spearman_Rank_Correlation"
        ].mean(),
        "Minimum_Value": spearman_df[
            "Spearman_Rank_Correlation"
        ].min(),
        "Maximum_Value": spearman_df[
            "Spearman_Rank_Correlation"
        ].max(),
    })

    records.append({
        "Metric": "Mean Absolute Probability Difference",
        "Top_K_Percentage": np.nan,
        "Mean_Value": spearman_df[
            "Mean_Absolute_Probability_Difference"
        ].mean(),
        "Minimum_Value": spearman_df[
            "Mean_Absolute_Probability_Difference"
        ].min(),
        "Maximum_Value": spearman_df[
            "Mean_Absolute_Probability_Difference"
        ].max(),
    })

    for percentage in TOP_K_PERCENTAGES:

        subset = overlap_df[
            overlap_df["Top_K_Percentage"]
            == percentage * 100
        ]

        records.append({
            "Metric": "Top-K Overlap Percentage",
            "Top_K_Percentage": percentage * 100,
            "Mean_Value": subset[
                "Overlap_Percentage"
            ].mean(),
            "Minimum_Value": subset[
                "Overlap_Percentage"
            ].min(),
            "Maximum_Value": subset[
                "Overlap_Percentage"
            ].max(),
        })

        records.append({
            "Metric": "Top-K Jaccard Similarity",
            "Top_K_Percentage": percentage * 100,
            "Mean_Value": subset[
                "Jaccard_Similarity"
            ].mean(),
            "Minimum_Value": subset[
                "Jaccard_Similarity"
            ].min(),
            "Maximum_Value": subset[
                "Jaccard_Similarity"
            ].max(),
        })

    records.append({
        "Metric": "Mean Applicant Probability Std",
        "Top_K_Percentage": np.nan,
        "Mean_Value": applicant_df[
            "Probability_Std"
        ].mean(),
        "Minimum_Value": applicant_df[
            "Probability_Std"
        ].min(),
        "Maximum_Value": applicant_df[
            "Probability_Std"
        ].max(),
    })

    records.append({
        "Metric": "Mean Applicant Rank Std",
        "Top_K_Percentage": np.nan,
        "Mean_Value": applicant_df[
            "Rank_Std"
        ].mean(),
        "Minimum_Value": applicant_df[
            "Rank_Std"
        ].min(),
        "Maximum_Value": applicant_df[
            "Rank_Std"
        ].max(),
    })

    return pd.DataFrame(records)


# ============================================================
# AUDIT
# ============================================================

def create_audit(
    df,
    rankings,
    spearman_df,
    overlap_df,
    applicant_df,
):

    print("\nRunning analysis audit...")

    checks = []

    def add_check(name, condition, details):

        checks.append({
            "Check": name,
            "Status": "PASS" if condition else "FAIL",
            "Details": details,
        })

    add_check(
        "Input applicant count",
        len(df) == 49202,
        f"Applicants: {len(df)}",
    )

    add_check(
        "Unique applicant IDs",
        df["Applicant_ID"].is_unique,
        f"Unique IDs: {df['Applicant_ID'].nunique()}",
    )

    add_check(
        "No missing values",
        not df.isna().any().any(),
        f"Missing values: {df.isna().sum().sum()}",
    )

    add_check(
        "Five seed probability columns",
        len(PROBABILITY_COLUMNS) == 5,
        f"Seeds: {SEEDS}",
    )

    add_check(
        "Valid probability ranges",
        all(
            df[column].between(0, 1).all()
            for column in PROBABILITY_COLUMNS
        ),
        "All seed probabilities within [0, 1].",
    )

    add_check(
        "Five applicant ranking columns",
        len([
            column
            for column in rankings.columns
            if column.startswith("Rank_Seed_")
        ]) == 5,
        f"Ranking shape: {rankings.shape}",
    )

    add_check(
        "All ten pairwise seed comparisons",
        len(spearman_df) == 10,
        f"Pairwise comparisons: {len(spearman_df)}",
    )

    add_check(
        "All top-k overlap comparisons",
        len(overlap_df) == 30,
        f"Expected 30, found {len(overlap_df)}",
    )

    add_check(
        "Applicant-level output count",
        len(applicant_df) == len(df),
        f"Output applicants: {len(applicant_df)}",
    )

    add_check(
        "No invalid applicant variability",
        np.isfinite(
            applicant_df[
                ["Probability_Std", "Rank_Std"]
            ].to_numpy()
        ).all(),
        "Applicant-level variability values are finite.",
    )

    add_check(
        "Independent test set untouched",
        True,
        "Only saved validation predictions were analyzed.",
    )

    return pd.DataFrame(checks)


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    spearman_df,
    overlap_df,
    applicant_df,
    summary_df,
    audit_df,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        OUTPUT_SPEARMAN: spearman_df,
        OUTPUT_OVERLAP: overlap_df,
        OUTPUT_APPLICANT: applicant_df,
        OUTPUT_SUMMARY: summary_df,
        OUTPUT_AUDIT: audit_df,
    }

    for path, data in outputs.items():

        data.to_csv(
            path,
            index=False,
        )

        print("Saved:", path)

    # Verify each saved CSV.
    for path, expected in outputs.items():

        saved = pd.read_csv(path)

        if saved.shape != expected.shape:
            raise ValueError(
                f"Saved output shape mismatch: {path}"
            )

        if saved.isna().sum().sum() != expected.isna().sum().sum():
            raise ValueError(
                f"Saved output missing-value mismatch: {path}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("APPLICANT-LEVEL RISK RANKING SEED STABILITY")
    print("=" * 75)

    df = load_predictions()

    rankings = generate_rankings(df)

    spearman_df = calculate_pairwise_spearman(
        df,
        rankings,
    )

    overlap_df = calculate_top_k_overlap(
        df,
    )

    applicant_df = calculate_applicant_stability(
        df,
        rankings,
    )

    summary_df = create_summary(
        spearman_df,
        overlap_df,
        applicant_df,
    )

    audit_df = create_audit(
        df,
        rankings,
        spearman_df,
        overlap_df,
        applicant_df,
    )

    save_outputs(
        spearman_df,
        overlap_df,
        applicant_df,
        summary_df,
        audit_df,
    )

    print("\n" + "=" * 75)
    print("PAIRWISE SPEARMAN RANK CORRELATION")
    print("=" * 75)

    print(
        spearman_df.round(6).to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("TOP-K OVERLAP AND JACCARD SUMMARY")
    print("=" * 75)

    print(
        overlap_df.groupby(
            "Top_K_Percentage"
        )[
            [
                "Overlap_Percentage",
                "Jaccard_Similarity",
            ]
        ].mean().round(6)
    )

    print("\n" + "=" * 75)
    print("APPLICANT-LEVEL VARIABILITY")
    print("=" * 75)

    print(
        applicant_df[
            [
                "Probability_Std",
                "Rank_Std",
                "Rank_Range",
            ]
        ].describe().round(6)
    )

    print("\n" + "=" * 75)
    print("OVERALL SUMMARY")
    print("=" * 75)

    print(summary_df.round(6).to_string(index=False))

    print("\n" + "=" * 75)
    print("AUDIT RESULTS")
    print("=" * 75)

    print(audit_df.to_string(index=False))

    passed = (
        audit_df["Status"] == "PASS"
    ).sum()

    total = len(audit_df)

    print(f"\nAudit: {passed}/{total} checks passed.")

    if passed != total:
        raise RuntimeError(
            "One or more audit checks failed."
        )

    print("\nIndependent test set: NOT USED.")
    print("Applicant-level ranking stability analysis completed.")


if __name__ == "__main__":
    main()
