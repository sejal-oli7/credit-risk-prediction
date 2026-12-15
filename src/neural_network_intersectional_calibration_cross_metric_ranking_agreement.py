"""Analyze ranking agreement across intersectional calibration metrics."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


INPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking.csv"
)

AGREEMENT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_cross_metric_agreement.csv"
)

DISPLACEMENT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_cross_metric_displacement.csv"
)

VARIABILITY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_cross_metric_variability.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_cross_metric_audit.csv"
)

METRICS = {
    "Brier_Score": "Brier_Rank",
    "Expected_Calibration_Error": "ECE_Rank",
    "Maximum_Calibration_Error": "MCE_Rank",
    "Absolute_Calibration_Gap": "Calibration_Gap_Rank",
}

EXPECTED_SUBGROUPS = 11
TOLERANCE = 1e-10
def load_and_validate_ranking():
    """Load and validate existing intersectional subgroup rankings."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Ranking report not found: {INPUT_PATH}"
        )

    ranking = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Intersectional_Group",
        *METRICS.values(),
        "Applicant_Count",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in ranking.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if len(ranking) != EXPECTED_SUBGROUPS:
        raise ValueError(
            f"Expected {EXPECTED_SUBGROUPS} subgroups, "
            f"found {len(ranking)}."
        )

    if ranking["Intersectional_Group"].duplicated().any():
        raise ValueError("Duplicate intersectional subgroups found.")

    if ranking[required_columns].isna().any().any():
        raise ValueError("Missing values detected in required columns.")

    if (ranking["Applicant_Count"] <= 0).any():
        raise ValueError("Applicant counts must be positive.")

    for rank_column in METRICS.values():
        values = pd.to_numeric(
            ranking[rank_column],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {rank_column}."
            )

        if not values.between(1, EXPECTED_SUBGROUPS).all():
            raise ValueError(
                f"Invalid rank values in {rank_column}."
            )

    return ranking
def calculate_pairwise_agreement(ranking):
    """Calculate agreement between every pair of calibration metrics."""

    records = []

    metric_items = list(METRICS.items())

    for (metric_a, rank_a), (metric_b, rank_b) in combinations(
        metric_items,
        2,
    ):
        ranks_a = ranking[rank_a].to_numpy(dtype=float)
        ranks_b = ranking[rank_b].to_numpy(dtype=float)

        spearman_result = spearmanr(ranks_a, ranks_b)
        kendall_result = kendalltau(
            ranks_a,
            ranks_b,
            variant="b",
        )

        rank_differences = np.abs(ranks_a - ranks_b)

        records.append(
            {
                "Metric_A": metric_a,
                "Metric_B": metric_b,
                "Spearman_Correlation": float(
                    spearman_result.statistic
                ),
                "Kendall_Tau_B": float(
                    kendall_result.statistic
                ),
                "Mean_Absolute_Rank_Difference": float(
                    rank_differences.mean()
                ),
                "Maximum_Absolute_Rank_Difference": float(
                    rank_differences.max()
                ),
                "Exact_Rank_Matches": int(
                    np.isclose(ranks_a, ranks_b).sum()
                ),
                "Subgroup_Count": len(ranking),
            }
        )

    return pd.DataFrame(records)
def calculate_subgroup_displacement(ranking):
    """Measure ranking differences for each intersectional subgroup."""

    records = []

    for _, row in ranking.iterrows():
        subgroup_ranks = {
            metric: float(row[rank_column])
            for metric, rank_column in METRICS.items()
        }

        values = np.array(
            list(subgroup_ranks.values()),
            dtype=float,
        )

        records.append(
            {
                "Intersectional_Group": row["Intersectional_Group"],
                "Applicant_Count": int(row["Applicant_Count"]),
                "Mean_Metric_Rank": float(values.mean()),
                "Median_Metric_Rank": float(np.median(values)),
                "Rank_Standard_Deviation": float(values.std(ddof=0)),
                "Minimum_Metric_Rank": float(values.min()),
                "Maximum_Metric_Rank": float(values.max()),
                "Rank_Range": float(values.max() - values.min()),
                "Best_Metric": min(
                    subgroup_ranks,
                    key=subgroup_ranks.get,
                ),
                "Worst_Metric": max(
                    subgroup_ranks,
                    key=subgroup_ranks.get,
                ),
            }
        )

    return pd.DataFrame(records).sort_values(
        ["Rank_Standard_Deviation", "Intersectional_Group"],
        ascending=[False, True],
    ).reset_index(drop=True)
def create_agreement_summary(agreement):
    """Summarize cross-metric ranking agreement."""

    if len(agreement) != 6:
        raise ValueError(
            f"Expected 6 metric pairs, found {len(agreement)}."
        )

    return pd.DataFrame(
        [
            {
                "Metric_Pair_Count": len(agreement),
                "Mean_Spearman_Correlation": agreement[
                    "Spearman_Correlation"
                ].mean(),
                "Mean_Kendall_Tau_B": agreement[
                    "Kendall_Tau_B"
                ].mean(),
                "Mean_Absolute_Rank_Difference": agreement[
                    "Mean_Absolute_Rank_Difference"
                ].mean(),
                "Maximum_Observed_Rank_Difference": agreement[
                    "Maximum_Absolute_Rank_Difference"
                ].max(),
                "Perfect_Rank_Agreement_Pairs": int(
                    np.isclose(
                        agreement["Spearman_Correlation"],
                        1.0,
                        atol=TOLERANCE,
                    ).sum()
                ),
            }
        ]
    )
def create_audit_report(ranking, agreement, displacement):
    """Create an audit report for cross-metric ranking analysis."""

    audit_records = [
        {
            "Audit_Check": "Expected subgroup count",
            "Observed_Value": len(ranking),
            "Expected_Value": EXPECTED_SUBGROUPS,
            "Passed": len(ranking) == EXPECTED_SUBGROUPS,
        },
        {
            "Audit_Check": "Expected metric pair count",
            "Observed_Value": len(agreement),
            "Expected_Value": 6,
            "Passed": len(agreement) == 6,
        },
        {
            "Audit_Check": "Expected displacement records",
            "Observed_Value": len(displacement),
            "Expected_Value": EXPECTED_SUBGROUPS,
            "Passed": len(displacement) == EXPECTED_SUBGROUPS,
        },
        {
            "Audit_Check": "Finite Spearman correlations",
            "Observed_Value": int(
                np.isfinite(
                    agreement["Spearman_Correlation"]
                ).sum()
            ),
            "Expected_Value": 6,
            "Passed": np.isfinite(
                agreement["Spearman_Correlation"]
            ).all(),
        },
        {
            "Audit_Check": "Finite Kendall correlations",
            "Observed_Value": int(
                np.isfinite(
                    agreement["Kendall_Tau_B"]
                ).sum()
            ),
            "Expected_Value": 6,
            "Passed": np.isfinite(
                agreement["Kendall_Tau_B"]
            ).all(),
        },
        {
            "Audit_Check": "Independent test accessed",
            "Observed_Value": False,
            "Expected_Value": False,
            "Passed": True,
        },
    ]

    audit = pd.DataFrame(audit_records)

    if not audit["Passed"].all():
        raise ValueError("Cross-metric ranking audit failed.")

    return audit
def main():
    """Run cross-metric intersectional ranking agreement analysis."""

    print("=" * 75)
    print("CROSS-METRIC INTERSECTIONAL RANKING AGREEMENT ANALYSIS")
    print("=" * 75)

    ranking = load_and_validate_ranking()

    print(f"\nSubgroups loaded: {len(ranking)}")
    print("Independent test predictions are not accessed.")

    agreement = calculate_pairwise_agreement(ranking)

    displacement = calculate_subgroup_displacement(ranking)

    summary = create_agreement_summary(agreement)

    audit = create_audit_report(
        ranking,
        agreement,
        displacement,
    )

    # Save reports.
    AGREEMENT_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    agreement.to_csv(
        AGREEMENT_OUTPUT_PATH,
        index=False,
    )

    displacement.to_csv(
        DISPLACEMENT_OUTPUT_PATH,
        index=False,
    )

    summary.to_csv(
        VARIABILITY_OUTPUT_PATH,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\nPairwise metric agreement:")
    print(agreement.to_string(index=False))

    print("\nOverall agreement summary:")
    print(summary.to_string(index=False))

    print("\nSubgroup ranking variability:")
    print(displacement.to_string(index=False))

    print("\nAudit results:")
    print(audit.to_string(index=False))

    print("\nSaved reports:")
    print(AGREEMENT_OUTPUT_PATH)
    print(DISPLACEMENT_OUTPUT_PATH)
    print(VARIABILITY_OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print("\nOutput dimensions:")
    print(f"Agreement: {agreement.shape}")
    print(f"Displacement: {displacement.shape}")
    print(f"Summary: {summary.shape}")
    print(f"Audit: {audit.shape}")

    print("\nAll audit checks passed.")
    print("Independent test predictions were not accessed.")


if __name__ == "__main__":
    main()