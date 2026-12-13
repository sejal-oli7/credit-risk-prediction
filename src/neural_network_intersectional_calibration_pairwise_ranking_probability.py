
"""Estimate pairwise intersectional subgroup ranking probabilities.

Uses existing bootstrap composite rankings generated from validation
predictions only. The independent test set is never accessed.

For each subgroup pair, estimate the probability that:
- Group A has a better (lower) composite rank.
- Group B has a better (lower) composite rank.
- Both groups have equal composite ranks.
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

PAIRWISE_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_probability.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_probability_summary.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_probability_audit.csv"
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

EXPECTED_BOOTSTRAP_REPETITIONS = 500
EXPECTED_GROUP_COUNT = 11
EXPECTED_PAIR_COUNT = 55

EXPECTED_ROWS = (
    EXPECTED_BOOTSTRAP_REPETITIONS
    * EXPECTED_GROUP_COUNT
)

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
    """Load and validate existing bootstrap ranking records."""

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

    data["Bootstrap_Iteration"] = pd.to_numeric(
        data["Bootstrap_Iteration"],
        errors="raise",
    )

    data["Composite_Rank"] = pd.to_numeric(
        data["Composite_Rank"],
        errors="raise",
    )

    if data[required_columns].isna().any().any():
        raise ValueError(
            "Missing values detected in required columns."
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

    if len(data) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(data)}."
        )

    iterations = sorted(
        data["Bootstrap_Iteration"].unique()
    )

    expected_iterations = list(
        range(1, EXPECTED_BOOTSTRAP_REPETITIONS + 1)
    )

    if iterations != expected_iterations:
        raise ValueError(
            "Bootstrap iterations are missing or unexpected."
        )

    groups = set(
        data["Intersectional_Group"].unique()
    )

    if groups != set(GROUP_ORDER):
        raise ValueError(
            "Bootstrap subgroup population does not match "
            "the expected 11 groups."
        )

    duplicate_count = int(
        data.duplicated(
            [
                "Bootstrap_Iteration",
                "Intersectional_Group",
            ]
        ).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate iteration-group records."
        )

    rows_per_iteration = (
        data.groupby("Bootstrap_Iteration")
        .size()
    )

    if not (
        rows_per_iteration == EXPECTED_GROUP_COUNT
    ).all():
        raise ValueError(
            "Every bootstrap iteration must contain exactly 11 groups."
        )

    if data["Random_State"].nunique() != 1:
        raise ValueError(
            "Unexpected multiple random states in bootstrap input."
        )

    return data


# ---------------------------------------------------------------------
# PAIRWISE COMPARISON
# ---------------------------------------------------------------------

def calculate_pairwise_probabilities(data):
    """Calculate paired win, loss, and tie probabilities."""

    rank_matrix = data.pivot(
        index="Bootstrap_Iteration",
        columns="Intersectional_Group",
        values="Composite_Rank",
    )

    rank_matrix = rank_matrix[
        GROUP_ORDER
    ]

    if rank_matrix.isna().any().any():
        raise ValueError(
            "Incomplete subgroup ranking matrix."
        )

    pairwise_records = []

    print("\nCalculating pairwise subgroup comparisons...")

    for group_a, group_b in combinations(
        GROUP_ORDER,
        2,
    ):

        rank_a = rank_matrix[
            group_a
        ].to_numpy(dtype=float)

        rank_b = rank_matrix[
            group_b
        ].to_numpy(dtype=float)

        difference = rank_a - rank_b

        group_a_wins = (
            difference < -TIE_TOLERANCE
        )

        group_b_wins = (
            difference > TIE_TOLERANCE
        )

        ties = (
            np.abs(difference) <= TIE_TOLERANCE
        )

        wins_a = int(
            group_a_wins.sum()
        )

        wins_b = int(
            group_b_wins.sum()
        )

        tie_count = int(
            ties.sum()
        )

        total = len(difference)

        if wins_a + wins_b + tie_count != total:
            raise ValueError(
                f"Comparison counts do not reconcile: "
                f"{group_a} vs {group_b}"
            )

        pairwise_records.append(
            {
                "Group_A": group_a,
                "Group_B": group_b,
                "Bootstrap_Comparisons": total,
                "Group_A_Wins": wins_a,
                "Group_B_Wins": wins_b,
                "Ties": tie_count,
                "Group_A_Win_Probability": wins_a / total,
                "Group_B_Win_Probability": wins_b / total,
                "Tie_Probability": tie_count / total,
                "Group_A_Win_Percentage": (
                    wins_a / total
                ) * 100,
                "Group_B_Win_Percentage": (
                    wins_b / total
                ) * 100,
                "Tie_Percentage": (
                    tie_count / total
                ) * 100,
                "Mean_Rank_Difference_A_minus_B": float(
                    np.mean(difference)
                ),
                "Median_Rank_Difference_A_minus_B": float(
                    np.median(difference)
                ),
            }
        )

    pairwise = pd.DataFrame(
        pairwise_records
    )

    return pairwise


# ---------------------------------------------------------------------
# PAIRWISE SUMMARY
# ---------------------------------------------------------------------

def calculate_pairwise_summary(pairwise):
    """Summarize each group's overall pairwise outcomes."""

    summary_records = []

    for group in GROUP_ORDER:

        wins = 0
        losses = 0
        ties = 0

        win_probabilities = []
        loss_probabilities = []
        tie_probabilities = []

        for _, row in pairwise.iterrows():

            if row["Group_A"] == group:

                wins += int(row["Group_A_Wins"])
                losses += int(row["Group_B_Wins"])
                ties += int(row["Ties"])

                win_probabilities.append(
                    row["Group_A_Win_Probability"]
                )

                loss_probabilities.append(
                    row["Group_B_Win_Probability"]
                )

                tie_probabilities.append(
                    row["Tie_Probability"]
                )

            elif row["Group_B"] == group:

                wins += int(row["Group_B_Wins"])
                losses += int(row["Group_A_Wins"])
                ties += int(row["Ties"])

                win_probabilities.append(
                    row["Group_B_Win_Probability"]
                )

                loss_probabilities.append(
                    row["Group_A_Win_Probability"]
                )

                tie_probabilities.append(
                    row["Tie_Probability"]
                )

        comparisons = (
            EXPECTED_BOOTSTRAP_REPETITIONS
            * (EXPECTED_GROUP_COUNT - 1)
        )

        summary_records.append(
            {
                "Intersectional_Group": group,
                "Opponent_Count": EXPECTED_GROUP_COUNT - 1,
                "Total_Pairwise_Comparisons": comparisons,
                "Total_Wins": wins,
                "Total_Losses": losses,
                "Total_Ties": ties,
                "Overall_Win_Probability": (
                    wins / comparisons
                ),
                "Overall_Loss_Probability": (
                    losses / comparisons
                ),
                "Overall_Tie_Probability": (
                    ties / comparisons
                ),
                "Mean_Opponent_Win_Probability": float(
                    np.mean(win_probabilities)
                ),
                "Mean_Opponent_Loss_Probability": float(
                    np.mean(loss_probabilities)
                ),
                "Mean_Opponent_Tie_Probability": float(
                    np.mean(tie_probabilities)
                ),
            }
        )

    summary = pd.DataFrame(
        summary_records
    )

    summary.sort_values(
        [
            "Overall_Win_Probability",
            "Intersectional_Group",
        ],
        ascending=[False, True],
        inplace=True,
    )

    summary.reset_index(
        drop=True,
        inplace=True,
    )

    summary.insert(
        0,
        "Pairwise_Rank",
        np.arange(1, len(summary) + 1),
    )

    return summary


# ---------------------------------------------------------------------
# AUDIT
# ---------------------------------------------------------------------

def create_audit_report(
    data,
    pairwise,
    summary,
):
    """Create input, comparison, and probability audit checks."""

    audit_rows = []

    def add_check(
        name,
        observed,
        expected,
        passed,
        description,
    ):
        audit_rows.append(
            {
                "Check": name,
                "Observed_Value": observed,
                "Expected_Value": expected,
                "Passed": bool(passed),
                "Description": description,
            }
        )

    add_check(
        "Input source",
        str(BOOTSTRAP_PATH),
        str(BOOTSTRAP_PATH),
        True,
        "Only previously generated validation bootstrap rankings are used.",
    )

    add_check(
        "Independent test set access",
        "Not accessed",
        "Not accessed",
        True,
        "No independent test predictions or labels are loaded.",
    )

    add_check(
        "Bootstrap record count",
        len(data),
        EXPECTED_ROWS,
        len(data) == EXPECTED_ROWS,
        "Expected 500 repetitions multiplied by 11 groups.",
    )

    add_check(
        "Bootstrap repetition count",
        data["Bootstrap_Iteration"].nunique(),
        EXPECTED_BOOTSTRAP_REPETITIONS,
        (
            data["Bootstrap_Iteration"].nunique()
            == EXPECTED_BOOTSTRAP_REPETITIONS
        ),
        "All expected bootstrap iterations are present.",
    )

    add_check(
        "Eligible subgroup count",
        data["Intersectional_Group"].nunique(),
        EXPECTED_GROUP_COUNT,
        (
            data["Intersectional_Group"].nunique()
            == EXPECTED_GROUP_COUNT
        ),
        "The existing 11 eligible subgroups are retained.",
    )

    add_check(
        "Duplicate iteration-group records",
        int(
            data.duplicated(
                [
                    "Bootstrap_Iteration",
                    "Intersectional_Group",
                ]
            ).sum()
        ),
        0,
        not data.duplicated(
            [
                "Bootstrap_Iteration",
                "Intersectional_Group",
            ]
        ).any(),
        "Each subgroup occurs once per bootstrap iteration.",
    )

    add_check(
        "Pairwise comparison count",
        len(pairwise),
        EXPECTED_PAIR_COUNT,
        len(pairwise) == EXPECTED_PAIR_COUNT,
        "All unique unordered subgroup pairs are compared.",
    )

    expected_comparisons = (
        EXPECTED_PAIR_COUNT
        * EXPECTED_BOOTSTRAP_REPETITIONS
    )

    add_check(
        "Total paired observations",
        int(pairwise["Bootstrap_Comparisons"].sum()),
        expected_comparisons,
        (
            int(pairwise["Bootstrap_Comparisons"].sum())
            == expected_comparisons
        ),
        "Each pair is compared in all 500 matching iterations.",
    )

    count_reconciliation = (
        pairwise["Group_A_Wins"]
        + pairwise["Group_B_Wins"]
        + pairwise["Ties"]
        == pairwise["Bootstrap_Comparisons"]
    ).all()

    add_check(
        "Pairwise outcome reconciliation",
        bool(count_reconciliation),
        True,
        count_reconciliation,
        "Wins, losses, and ties sum to 500 for every pair.",
    )

    probability_sums = (
        pairwise["Group_A_Win_Probability"]
        + pairwise["Group_B_Win_Probability"]
        + pairwise["Tie_Probability"]
    )

    probability_valid = np.allclose(
        probability_sums,
        1.0,
        atol=1e-12,
    )

    add_check(
        "Pairwise probability sums",
        bool(probability_valid),
        True,
        probability_valid,
        "Win, loss, and tie probabilities sum to one.",
    )

    finite_probabilities = np.isfinite(
        pairwise[
            [
                "Group_A_Win_Probability",
                "Group_B_Win_Probability",
                "Tie_Probability",
            ]
        ].to_numpy()
    ).all()

    add_check(
        "Finite probability values",
        bool(finite_probabilities),
        True,
        finite_probabilities,
        "All estimated probabilities are finite.",
    )

    bounded_probabilities = pairwise[
        [
            "Group_A_Win_Probability",
            "Group_B_Win_Probability",
            "Tie_Probability",
        ]
    ].apply(
        lambda column: column.between(0, 1).all()
    ).all()

    add_check(
        "Probability bounds",
        bool(bounded_probabilities),
        True,
        bounded_probabilities,
        "Every estimated probability lies in [0, 1].",
    )

    expected_summary_rows = EXPECTED_GROUP_COUNT

    add_check(
        "Summary record count",
        len(summary),
        expected_summary_rows,
        len(summary) == expected_summary_rows,
        "One aggregate pairwise summary per subgroup.",
    )

    total_summary_comparisons = int(
        summary["Total_Pairwise_Comparisons"].sum()
    )

    expected_summary_comparisons = (
        EXPECTED_GROUP_COUNT
        * (EXPECTED_GROUP_COUNT - 1)
        * EXPECTED_BOOTSTRAP_REPETITIONS
    )

    add_check(
        "Summary comparison count",
        total_summary_comparisons,
        expected_summary_comparisons,
        (
            total_summary_comparisons
            == expected_summary_comparisons
        ),
        "Each subgroup is compared with 10 opponents over 500 iterations.",
    )

    return pd.DataFrame(audit_rows)


# ---------------------------------------------------------------------
# OUTPUT VALIDATION
# ---------------------------------------------------------------------

def validate_outputs(
    pairwise,
    summary,
    audit,
):
    """Validate all generated pairwise outputs."""

    if pairwise.empty or summary.empty or audit.empty:
        raise ValueError("One or more output tables are empty.")

    if not audit["Passed"].all():
        failed = audit.loc[
            ~audit["Passed"],
            "Check",
        ].tolist()

        raise ValueError(
            f"Audit checks failed: {failed}"
        )

    if not np.isfinite(
        summary[
            [
                "Overall_Win_Probability",
                "Overall_Loss_Probability",
                "Overall_Tie_Probability",
            ]
        ].to_numpy()
    ).all():
        raise ValueError(
            "Invalid aggregate summary probabilities."
        )

    if not np.allclose(
        (
            summary["Overall_Win_Probability"]
            + summary["Overall_Loss_Probability"]
            + summary["Overall_Tie_Probability"]
        ),
        1.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Aggregate summary probabilities do not sum to one."
        )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    print("=" * 75)
    print("PAIRWISE INTERSECTIONAL SUBGROUP RANKING PROBABILITY")
    print("=" * 75)

    print("\nLoading existing bootstrap ranking results...")

    data = load_bootstrap_data()

    print(f"Bootstrap records loaded: {len(data):,}")
    print(
        "Bootstrap repetitions:",
        data["Bootstrap_Iteration"].nunique(),
    )
    print(
        "Eligible subgroups:",
        data["Intersectional_Group"].nunique(),
    )

    print("\nIndependent test set is not accessed.")

    pairwise = calculate_pairwise_probabilities(
        data
    )

    summary = calculate_pairwise_summary(
        pairwise
    )

    audit = create_audit_report(
        data,
        pairwise,
        summary,
    )

    validate_outputs(
        pairwise,
        summary,
        audit,
    )

    # Save only after every audit check passes.
    pairwise.to_csv(
        PAIRWISE_OUTPUT_PATH,
        index=False,
    )

    summary.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\nAUDIT RESULTS")
    print("-" * 75)

    print(
        audit[
            [
                "Check",
                "Observed_Value",
                "Passed",
            ]
        ].to_string(index=False)
    )

    print("\nPAIRWISE SUMMARY")
    print("-" * 75)

    print(
        summary[
            [
                "Pairwise_Rank",
                "Intersectional_Group",
                "Overall_Win_Probability",
                "Overall_Loss_Probability",
                "Overall_Tie_Probability",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print("-" * 75)

    print(PAIRWISE_OUTPUT_PATH)
    print(SUMMARY_OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print("\nAll audit checks passed.")
    print("Independent test set was not accessed.")


if __name__ == "__main__":
    main()
