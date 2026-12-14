"""Analyze pairwise intersectional subgroup ranking margins.

Uses existing bootstrap composite rankings generated from validation
predictions only. The independent test set is never accessed.

Positive margin means Group A has a better (lower) composite rank.
Negative margin means Group B has a better composite rank.
Zero margin means both groups have equal composite ranks.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

BOOTSTRAP_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_stability.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_margin.csv"
)

SUMMARY_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_margin_summary.csv"
)

AUDIT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_margin_audit.csv"
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

EXPECTED_REPETITIONS = 500
EXPECTED_GROUP_COUNT = 11
EXPECTED_PAIR_COUNT = 55

TIE_TOLERANCE = 1e-12

GROUP_ORDER = [
    "F_Under25",
    "F_25-34",
    "F_35-44",
    "F_45-54",
    "F_55-64",
    "F_65+",
    "M_Under25",
    "M_25-34",
    "M_35-44",
    "M_45-54",
    "M_55-64",
]


# ---------------------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------------------

def load_bootstrap_data():
    """Load and validate bootstrap composite ranking records."""

    if not BOOTSTRAP_PATH.exists():
        raise FileNotFoundError(BOOTSTRAP_PATH)

    data = pd.read_csv(BOOTSTRAP_PATH)

    required_columns = [
        "Bootstrap_Iteration",
        "Random_State",
        "Intersectional_Group",
        "Composite_Rank",
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if data.empty:
        raise ValueError("Bootstrap input is empty.")

    if data[required_columns].isna().any().any():
        raise ValueError(
            "Missing values in required columns."
        )

    data["Bootstrap_Iteration"] = pd.to_numeric(
        data["Bootstrap_Iteration"],
        errors="raise",
    )

    data["Composite_Rank"] = pd.to_numeric(
        data["Composite_Rank"],
        errors="raise",
    )

    if not np.isfinite(data["Composite_Rank"]).all():
        raise ValueError(
            "Non-finite composite ranks detected."
        )

    if not data["Composite_Rank"].between(
        1,
        EXPECTED_GROUP_COUNT,
    ).all():
        raise ValueError(
            "Composite ranks must be between 1 and 11."
        )

    if not np.equal(
        data["Bootstrap_Iteration"],
        np.floor(data["Bootstrap_Iteration"]),
    ).all():
        raise ValueError(
            "Bootstrap iteration identifiers must be integers."
        )

    data["Bootstrap_Iteration"] = (
        data["Bootstrap_Iteration"].astype(int)
    )

    if len(data) != (
        EXPECTED_REPETITIONS * EXPECTED_GROUP_COUNT
    ):
        raise ValueError(
            "Unexpected number of bootstrap records."
        )

    if sorted(
        data["Bootstrap_Iteration"].unique()
    ) != list(range(1, EXPECTED_REPETITIONS + 1)):
        raise ValueError(
            "Missing or unexpected bootstrap iterations."
        )

    if set(
        data["Intersectional_Group"].unique()
    ) != set(GROUP_ORDER):
        raise ValueError(
            "Unexpected intersectional subgroup population."
        )

    if data.duplicated(
        [
            "Bootstrap_Iteration",
            "Intersectional_Group",
        ]
    ).any():
        raise ValueError(
            "Duplicate iteration-group records detected."
        )

    if data["Random_State"].nunique() != 1:
        raise ValueError(
            "Unexpected multiple random states."
        )

    return data


# ---------------------------------------------------------------------
# PAIRWISE MARGIN ANALYSIS
# ---------------------------------------------------------------------

def calculate_pairwise_margins(data):
    """Calculate ranking margin distributions for all subgroup pairs."""

    rank_matrix = data.pivot(
        index="Bootstrap_Iteration",
        columns="Intersectional_Group",
        values="Composite_Rank",
    )

    rank_matrix = rank_matrix[GROUP_ORDER]

    if rank_matrix.isna().any().any():
        raise ValueError(
            "Incomplete bootstrap ranking matrix."
        )

    records = []

    print("\nCalculating pairwise ranking margins...")

    for group_a, group_b in combinations(
        GROUP_ORDER,
        2,
    ):

        rank_a = rank_matrix[group_a].to_numpy(
            dtype=float
        )

        rank_b = rank_matrix[group_b].to_numpy(
            dtype=float
        )

        margins = rank_b - rank_a

        positive = margins > TIE_TOLERANCE
        negative = margins < -TIE_TOLERANCE
        ties = np.abs(margins) <= TIE_TOLERANCE

        positive_count = int(positive.sum())
        negative_count = int(negative.sum())
        tie_count = int(ties.sum())

        total = len(margins)

        if positive_count + negative_count + tie_count != total:
            raise ValueError(
                f"Margin outcomes do not reconcile: "
                f"{group_a} vs {group_b}"
            )

        records.append(
            {
                "Group_A": group_a,
                "Group_B": group_b,
                "Bootstrap_Comparisons": total,
                "Mean_Margin_A_minus_B": float(
                    np.mean(margins)
                ),
                "Median_Margin_A_minus_B": float(
                    np.median(margins)
                ),
                "Standard_Deviation": float(
                    np.std(margins, ddof=1)
                ),
                "Minimum_Margin": float(
                    np.min(margins)
                ),
                "Maximum_Margin": float(
                    np.max(margins)
                ),
                "Q25_Margin": float(
                    np.percentile(margins, 25)
                ),
                "Q75_Margin": float(
                    np.percentile(margins, 75)
                ),
                "Positive_Margin_Count": positive_count,
                "Negative_Margin_Count": negative_count,
                "Tie_Count": tie_count,
                "Positive_Margin_Probability": (
                    positive_count / total
                ),
                "Negative_Margin_Probability": (
                    negative_count / total
                ),
                "Tie_Probability": (
                    tie_count / total
                ),
                "Mean_Absolute_Margin": float(
                    np.mean(np.abs(margins))
                ),
                "Median_Absolute_Margin": float(
                    np.median(np.abs(margins))
                ),
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------
# PAIRWISE MARGIN SUMMARY
# ---------------------------------------------------------------------

def calculate_summary(pairwise):
    """Summarize average pairwise margins for each subgroup."""

    records = []

    for group in GROUP_ORDER:

        margins = []

        for _, row in pairwise.iterrows():

            if row["Group_A"] == group:
                margins.append(
                    row["Mean_Margin_A_minus_B"]
                )

            elif row["Group_B"] == group:
                margins.append(
                    -row["Mean_Margin_A_minus_B"]
                )

        records.append(
            {
                "Intersectional_Group": group,
                "Opponent_Count": len(margins),
                "Mean_Pairwise_Margin": float(
                    np.mean(margins)
                ),
                "Median_Pairwise_Margin": float(
                    np.median(margins)
                ),
                "Mean_Absolute_Pairwise_Margin": float(
                    np.mean(np.abs(margins))
                ),
                "Best_Mean_Margin": float(
                    np.max(margins)
                ),
                "Worst_Mean_Margin": float(
                    np.min(margins)
                ),
            }
        )

    summary = pd.DataFrame(records)

    summary.sort_values(
        "Mean_Pairwise_Margin",
        ascending=False,
        inplace=True,
    )

    summary.reset_index(
        drop=True,
        inplace=True,
    )

    return summary


# ---------------------------------------------------------------------
# AUDIT
# ---------------------------------------------------------------------

def create_audit(data, pairwise, summary):
    """Validate generated pairwise margin outputs."""

    checks = []

    def add_check(name, passed, details):
        checks.append(
            {
                "Check": name,
                "Passed": bool(passed),
                "Details": details,
            }
        )

    add_check(
        "Expected bootstrap records",
        len(data) == 5500,
        f"Observed records: {len(data)}",
    )

    add_check(
        "Expected bootstrap repetitions",
        data["Bootstrap_Iteration"].nunique()
        == EXPECTED_REPETITIONS,
        f"Observed repetitions: "
        f"{data['Bootstrap_Iteration'].nunique()}",
    )

    add_check(
        "Expected subgroup count",
        data["Intersectional_Group"].nunique()
        == EXPECTED_GROUP_COUNT,
        f"Observed groups: "
        f"{data['Intersectional_Group'].nunique()}",
    )

    add_check(
        "Expected pair count",
        len(pairwise) == EXPECTED_PAIR_COUNT,
        f"Observed pairs: {len(pairwise)}",
    )

    add_check(
        "Comparisons per pair",
        (
            pairwise["Bootstrap_Comparisons"]
            == EXPECTED_REPETITIONS
        ).all(),
        "Each pair must contain 500 comparisons.",
    )

    add_check(
        "Margin outcome reconciliation",
        (
            pairwise["Positive_Margin_Count"]
            + pairwise["Negative_Margin_Count"]
            + pairwise["Tie_Count"]
            == EXPECTED_REPETITIONS
        ).all(),
        "Positive, negative and tie counts reconcile.",
    )

    probability_columns = [
        "Positive_Margin_Probability",
        "Negative_Margin_Probability",
        "Tie_Probability",
    ]

    probability_sums = pairwise[
        probability_columns
    ].sum(axis=1)

    add_check(
        "Probability sums",
        np.allclose(probability_sums, 1.0),
        "Pairwise probabilities sum to one.",
    )

    numeric_columns = pairwise.select_dtypes(
        include=[np.number]
    )

    add_check(
        "Finite numeric outputs",
        np.isfinite(numeric_columns.to_numpy()).all(),
        "No non-finite numeric values.",
    )

    add_check(
        "Expected summary groups",
        len(summary) == EXPECTED_GROUP_COUNT,
        f"Observed summary rows: {len(summary)}",
    )

    add_check(
        "Summary opponent counts",
        (summary["Opponent_Count"] == 10).all(),
        "Each subgroup has ten opponents.",
    )

    audit = pd.DataFrame(checks)

    return audit


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    """Run the complete pairwise ranking margin analysis."""

    print("=" * 72)
    print("PAIRWISE INTERSECTIONAL RANKING MARGIN ANALYSIS")
    print("=" * 72)

    data = load_bootstrap_data()

    print(f"\nBootstrap records: {len(data):,}")

    pairwise = calculate_pairwise_margins(data)

    summary = calculate_summary(pairwise)

    audit = create_audit(
        data,
        pairwise,
        summary,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pairwise.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    audit.to_csv(
        AUDIT_PATH,
        index=False,
    )

    print("\nPAIRWISE MARGIN SUMMARY")
    print(summary.to_string(index=False))

    print("\nAUDIT RESULTS")
    print(audit.to_string(index=False))

    if not audit["Passed"].all():
        raise RuntimeError(
            "One or more audit checks failed."
        )

    print("\nAll audit checks passed.")

    print("\nGenerated files:")
    print(OUTPUT_PATH)
    print(SUMMARY_PATH)
    print(AUDIT_PATH)


if __name__ == "__main__":
    main()