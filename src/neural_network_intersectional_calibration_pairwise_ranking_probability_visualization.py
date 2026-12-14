
"""Visualize pairwise intersectional subgroup ranking probabilities.

Uses pairwise probability summaries generated from validation-only
bootstrap rankings. The independent test set is never accessed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

PAIRWISE_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_probability.csv"
)

SUMMARY_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_probability_summary.csv"
)

AUDIT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_probability_audit.csv"
)

FIGURE_DIR = Path("reports/figures")

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# OUTPUT PATHS
# ---------------------------------------------------------------------

WIN_RANKING_FIGURE = FIGURE_DIR / (
    "neural_network_intersectional_calibration_pairwise_win_probability.png"
)

HEATMAP_FIGURE = FIGURE_DIR / (
    "neural_network_intersectional_calibration_pairwise_win_heatmap.png"
)

OUTCOME_FIGURE = FIGURE_DIR / (
    "neural_network_intersectional_calibration_pairwise_outcome_comparison.png"
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

EXPECTED_PAIR_COUNT = 55
EXPECTED_GROUP_COUNT = 11
EXPECTED_BOOTSTRAP_REPETITIONS = 500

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
# LOAD AND VALIDATE DATA
# ---------------------------------------------------------------------

def load_data():
    """Load pairwise summaries and verify audit results."""

    for path in [
        PAIRWISE_PATH,
        SUMMARY_PATH,
        AUDIT_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    pairwise = pd.read_csv(PAIRWISE_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    audit = pd.read_csv(AUDIT_PATH)

    if len(pairwise) != EXPECTED_PAIR_COUNT:
        raise ValueError(
            f"Expected 55 pairwise records, found {len(pairwise)}."
        )

    if len(summary) != EXPECTED_GROUP_COUNT:
        raise ValueError(
            f"Expected 11 subgroup records, found {len(summary)}."
        )

    if not audit["Passed"].astype(bool).all():
        raise ValueError(
            "The upstream pairwise analysis contains failed audit checks."
        )

    required_pairwise = [
        "Group_A",
        "Group_B",
        "Group_A_Win_Probability",
        "Group_B_Win_Probability",
        "Tie_Probability",
    ]

    required_summary = [
        "Pairwise_Rank",
        "Intersectional_Group",
        "Overall_Win_Probability",
        "Overall_Loss_Probability",
        "Overall_Tie_Probability",
    ]

    for column in required_pairwise:
        if column not in pairwise.columns:
            raise ValueError(
                f"Missing pairwise column: {column}"
            )

    for column in required_summary:
        if column not in summary.columns:
            raise ValueError(
                f"Missing summary column: {column}"
            )

    if set(summary["Intersectional_Group"]) != set(GROUP_ORDER):
        raise ValueError(
            "Unexpected subgroup population in summary."
        )

    probability_columns = [
        "Group_A_Win_Probability",
        "Group_B_Win_Probability",
        "Tie_Probability",
    ]

    if not np.isfinite(
        pairwise[probability_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite pairwise probabilities detected."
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
            "Non-finite summary probabilities detected."
        )

    pair_probability_sum = (
        pairwise["Group_A_Win_Probability"]
        + pairwise["Group_B_Win_Probability"]
        + pairwise["Tie_Probability"]
    )

    if not np.allclose(
        pair_probability_sum,
        1.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Pairwise probabilities do not sum to one."
        )

    summary_probability_sum = (
        summary["Overall_Win_Probability"]
        + summary["Overall_Loss_Probability"]
        + summary["Overall_Tie_Probability"]
    )

    if not np.allclose(
        summary_probability_sum,
        1.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Summary probabilities do not sum to one."
        )

    return pairwise, summary


# ---------------------------------------------------------------------
# VISUALIZATION 1: OVERALL WIN PROBABILITY
# ---------------------------------------------------------------------

def plot_win_probability_ranking(summary):
    """Plot overall pairwise win probability by subgroup."""

    data = summary.sort_values(
        "Overall_Win_Probability",
        ascending=True,
    ).copy()

    fig, ax = plt.subplots(
        figsize=(11, 8),
    )

    bars = ax.barh(
        data["Intersectional_Group"],
        data["Overall_Win_Probability"] * 100,
    )

    for bar, value in zip(
        bars,
        data["Overall_Win_Probability"] * 100,
    ):
        ax.text(
            value + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
            fontsize=9,
        )

    ax.set_title(
        "Overall Pairwise Ranking Win Probability",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Win Probability (%)"
    )

    ax.set_ylabel(
        "Intersectional Subgroup"
    )

    ax.set_xlim(
        0,
        110,
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.35,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        WIN_RANKING_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {WIN_RANKING_FIGURE}"
    )


# ---------------------------------------------------------------------
# VISUALIZATION 2: PAIRWISE WIN PROBABILITY HEATMAP
# ---------------------------------------------------------------------

def plot_pairwise_heatmap(pairwise):
    """Create a directional pairwise win-probability matrix."""

    matrix = pd.DataFrame(
        np.nan,
        index=GROUP_ORDER,
        columns=GROUP_ORDER,
        dtype=float,
    )

    for group in GROUP_ORDER:
        matrix.loc[group, group] = 0.5

    for _, row in pairwise.iterrows():

        group_a = row["Group_A"]
        group_b = row["Group_B"]

        probability_a = row[
            "Group_A_Win_Probability"
        ]

        probability_b = row[
            "Group_B_Win_Probability"
        ]

        tie_probability = row[
            "Tie_Probability"
        ]

        # Split tie probability equally for directional display.
        directional_a = (
            probability_a + 0.5 * tie_probability
        )

        directional_b = (
            probability_b + 0.5 * tie_probability
        )

        matrix.loc[
            group_a,
            group_b,
        ] = directional_a

        matrix.loc[
            group_b,
            group_a,
        ] = directional_b

    if matrix.isna().any().any():
        raise ValueError(
            "Incomplete pairwise heatmap matrix."
        )

    fig, ax = plt.subplots(
        figsize=(12, 10),
    )

    image = ax.imshow(
        matrix.to_numpy() * 100,
        aspect="auto",
        vmin=0,
        vmax=100,
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
    )

    colorbar.set_label(
        "Directional Win Probability (%)"
    )

    ax.set_xticks(
        np.arange(len(GROUP_ORDER))
    )

    ax.set_yticks(
        np.arange(len(GROUP_ORDER))
    )

    ax.set_xticklabels(
        GROUP_ORDER,
        rotation=45,
        ha="right",
    )

    ax.set_yticklabels(
        GROUP_ORDER,
    )

    for i in range(len(GROUP_ORDER)):
        for j in range(len(GROUP_ORDER)):

            value = matrix.iloc[i, j] * 100

            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
            )

    ax.set_title(
        "Pairwise Intersectional Subgroup Win Probability Heatmap",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "Compared Against"
    )

    ax.set_ylabel(
        "Subgroup"
    )

    fig.tight_layout()

    fig.savefig(
        HEATMAP_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {HEATMAP_FIGURE}"
    )


# ---------------------------------------------------------------------
# VISUALIZATION 3: WIN / LOSS / TIE COMPARISON
# ---------------------------------------------------------------------

def plot_outcome_comparison(summary):
    """Plot overall win, loss, and tie probability."""

    data = summary.sort_values(
        "Pairwise_Rank",
        ascending=False,
    ).copy()

    positions = np.arange(
        len(data)
    )

    fig, ax = plt.subplots(
        figsize=(12, 8),
    )

    win = (
        data["Overall_Win_Probability"].to_numpy()
        * 100
    )

    loss = (
        data["Overall_Loss_Probability"].to_numpy()
        * 100
    )

    tie = (
        data["Overall_Tie_Probability"].to_numpy()
        * 100
    )

    ax.barh(
        positions,
        win,
        label="Win",
    )

    ax.barh(
        positions,
        loss,
        left=win,
        label="Loss",
    )

    ax.barh(
        positions,
        tie,
        left=win + loss,
        label="Tie",
    )

    ax.set_yticks(
        positions
    )

    ax.set_yticklabels(
        data["Intersectional_Group"]
    )

    ax.set_xlim(
        0,
        100,
    )

    ax.set_xlabel(
        "Pairwise Outcome Probability (%)"
    )

    ax.set_ylabel(
        "Intersectional Subgroup"
    )

    ax.set_title(
        "Pairwise Win, Loss, and Tie Probability Comparison",
        fontsize=14,
        fontweight="bold",
    )

    ax.legend(
        loc="lower right",
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTCOME_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {OUTCOME_FIGURE}"
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    print("=" * 75)
    print(
        "PAIRWISE RANKING PROBABILITY VISUALIZATION"
    )
    print("=" * 75)

    pairwise, summary = load_data()

    print(
        f"\nPairwise records loaded: {len(pairwise)}"
    )

    print(
        f"Subgroup summaries loaded: {len(summary)}"
    )

    print(
        "\nUpstream audit checks passed."
    )

    print(
        "Independent test set is not accessed."
    )

    print(
        "\nGenerating visualizations..."
    )

    plot_win_probability_ranking(
        summary
    )

    plot_pairwise_heatmap(
        pairwise
    )

    plot_outcome_comparison(
        summary
    )

    generated_files = [
        WIN_RANKING_FIGURE,
        HEATMAP_FIGURE,
        OUTCOME_FIGURE,
    ]

    for path in generated_files:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Visualization output missing or empty: {path}"
            )

    print("\nVISUALIZATION SUMMARY")
    print("-" * 75)

    for path in generated_files:
        print(
            f"{path} | {path.stat().st_size:,} bytes"
        )

    print(
        "\nAll three visualizations generated successfully."
    )

    print(
        "Independent test set was not accessed."
    )


if __name__ == "__main__":
    main()
