
"""
Visualize applicant-level risk ranking stability across random seeds.

Input:
    reports/neural_network_applicant_ranking_seed_pairwise_spearman.csv
    reports/neural_network_applicant_ranking_seed_pairwise_overlap.csv
    reports/neural_network_applicant_ranking_seed_stability.csv

Outputs:
    Four PNG visualizations in reports/figures/

Validation predictions only. Independent test set is not used.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

SPEARMAN_FILE = (
    REPORT_DIR
    / "neural_network_applicant_ranking_seed_pairwise_spearman.csv"
)

OVERLAP_FILE = (
    REPORT_DIR
    / "neural_network_applicant_ranking_seed_pairwise_overlap.csv"
)

STABILITY_FILE = (
    REPORT_DIR
    / "neural_network_applicant_ranking_seed_stability.csv"
)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 21, 100, 2026, 7]


def load_data():

    print("\nLoading ranking stability analysis outputs...")

    spearman = pd.read_csv(SPEARMAN_FILE)
    overlap = pd.read_csv(OVERLAP_FILE)
    stability = pd.read_csv(STABILITY_FILE)

    print("Spearman shape:", spearman.shape)
    print("Overlap shape:", overlap.shape)
    print("Applicant stability shape:", stability.shape)

    return spearman, overlap, stability


def plot_spearman_heatmap(spearman):

    print("\nCreating Spearman correlation heatmap...")

    matrix = pd.DataFrame(
        np.eye(len(SEEDS)),
        index=SEEDS,
        columns=SEEDS,
    )

    for _, row in spearman.iterrows():

        seed_a = int(row["Seed_A"])
        seed_b = int(row["Seed_B"])

        correlation = row["Spearman_Rank_Correlation"]

        matrix.loc[seed_a, seed_b] = correlation
        matrix.loc[seed_b, seed_a] = correlation

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        vmin=0.95,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Spearman Rank Correlation"},
    )

    plt.title(
        "Applicant Risk Ranking Stability Across Seeds",
        fontsize=14,
        pad=15,
    )

    plt.xlabel("Random Seed")
    plt.ylabel("Random Seed")

    plt.tight_layout()

    output = (
        FIGURE_DIR
        / "neural_network_applicant_ranking_seed_spearman_heatmap.png"
    )

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


def plot_top_k_overlap(overlap):

    print("\nCreating top-k overlap comparison...")

    summary = (
        overlap.groupby("Top_K_Percentage")[
            ["Overlap_Percentage", "Jaccard_Similarity"]
        ]
        .mean()
        .reset_index()
    )

    x = np.arange(len(summary))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        summary["Overlap_Percentage"] * 100,
        width,
        label="Overlap Percentage",
    )

    ax.bar(
        x + width / 2,
        summary["Jaccard_Similarity"] * 100,
        width,
        label="Jaccard Similarity",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Top {int(value)}%" for value in summary["Top_K_Percentage"]]
    )

    ax.set_ylabel("Similarity (%)")
    ax.set_xlabel("Highest-Risk Applicant Group")

    ax.set_title(
        "Top-K Applicant Selection Stability Across Seeds"
    )

    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output = (
        FIGURE_DIR
        / "neural_network_applicant_ranking_seed_topk_overlap.png"
    )

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


def plot_probability_variability(stability):

    print("\nCreating probability variability distribution...")

    values = stability["Probability_Std"].dropna()

    plt.figure(figsize=(10, 6))

    sns.histplot(
        values,
        bins=50,
        kde=True,
    )

    plt.axvline(
        values.mean(),
        linestyle="--",
        label=f"Mean = {values.mean():.4f}",
    )

    plt.axvline(
        values.median(),
        linestyle=":",
        label=f"Median = {values.median():.4f}",
    )

    plt.xlabel("Standard Deviation of Predicted Probability")
    plt.ylabel("Number of Applicants")

    plt.title(
        "Applicant-Level Prediction Probability Variability"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output = (
        FIGURE_DIR
        / "neural_network_applicant_ranking_seed_probability_variability.png"
    )

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


def plot_rank_variability(stability):

    print("\nCreating rank variability distribution...")

    values = stability["Rank_Std"].dropna()

    plt.figure(figsize=(10, 6))

    sns.histplot(
        values,
        bins=50,
        kde=True,
    )

    plt.axvline(
        values.mean(),
        linestyle="--",
        label=f"Mean = {values.mean():.2f}",
    )

    plt.axvline(
        values.median(),
        linestyle=":",
        label=f"Median = {values.median():.2f}",
    )

    plt.xlabel("Standard Deviation of Applicant Risk Rank")
    plt.ylabel("Number of Applicants")

    plt.title(
        "Applicant-Level Risk Ranking Position Variability"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output = (
        FIGURE_DIR
        / "neural_network_applicant_ranking_seed_rank_variability.png"
    )

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


def main():

    print("=" * 75)
    print("APPLICANT RANKING SEED STABILITY VISUALIZATION")
    print("=" * 75)

    spearman, overlap, stability = load_data()

    plot_spearman_heatmap(spearman)
    plot_top_k_overlap(overlap)
    plot_probability_variability(stability)
    plot_rank_variability(stability)

    print("\n" + "=" * 75)
    print("VISUALIZATION COMPLETED")
    print("=" * 75)

    print("Generated figures: 4")
    print("Output directory:", FIGURE_DIR)
    print("Independent test set: NOT USED")


if __name__ == "__main__":
    main()
