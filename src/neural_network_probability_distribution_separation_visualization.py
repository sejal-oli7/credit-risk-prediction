
"""
Probability Distribution Separation Visualization
Home Credit Default Risk Prediction

Visualizes validation probability distribution separation
between actual default and non-default applicants.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "reports/neural_network_probability_distribution_separation.csv"
)

FIGURE_DIR = Path("reports/figures")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = [
    "Overall",
    "F_Under 25",
    "F_25-34",
    "F_35-44",
    "F_45-54",
    "F_55-64",
    "F_65+",
    "M_Under 25",
    "M_25-34",
    "M_35-44",
    "M_45-54",
    "M_55-64",
]

REQUIRED_COLUMNS = [
    "Group",
    "Total_Applicants",
    "KS_Statistic",
    "Wasserstein_Distance",
    "Overlap_Coefficient",
    "Distribution_Separation",
    "Non_Default_Mean",
    "Default_Mean",
]


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("=" * 75)
    print("PROBABILITY DISTRIBUTION SEPARATION VISUALIZATION")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df["Group"].duplicated().any():
        raise ValueError("Duplicate groups found.")

    if not np.isfinite(
        df[REQUIRED_COLUMNS[1:]].select_dtypes(
            include=[np.number]
        ).to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite numerical values detected.")

    df["Group"] = pd.Categorical(
        df["Group"],
        categories=GROUP_ORDER,
        ordered=True,
    )

    df = df.sort_values("Group").reset_index(drop=True)

    if "Overall" not in df["Group"].astype(str).values:
        raise ValueError("Overall result is missing.")

    print(f"Records loaded: {len(df)}")
    print("Input validation passed.")

    return df


# ============================================================
# COMMON SETTINGS
# ============================================================

def format_group_labels(groups):

    return [
        str(group).replace("_", "\n")
        for group in groups
    ]


def save_figure(filename):

    output_path = FIGURE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_path}")


# ============================================================
# FIGURE 1: KS STATISTIC AND WASSERSTEIN DISTANCE
# ============================================================

def plot_distribution_distance(df):

    data = df[df["Group"].astype(str) != "Overall"].copy()

    x = np.arange(len(data))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(
        x - width / 2,
        data["KS_Statistic"],
        width,
        label="KS Statistic",
    )

    ax.bar(
        x + width / 2,
        data["Wasserstein_Distance"],
        width,
        label="Wasserstein Distance",
    )

    ax.set_title(
        "Probability Distribution Distance by Gender and Age",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Intersectional Group")
    ax.set_ylabel("Distance Value")

    ax.set_xticks(x)
    ax.set_xticklabels(
        format_group_labels(data["Group"]),
        rotation=0,
        fontsize=9,
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        "neural_network_probability_distribution_distance.png"
    )


# ============================================================
# FIGURE 2: OVERLAP AND DISTRIBUTION SEPARATION
# ============================================================

def plot_overlap_and_separation(df):

    data = df[df["Group"].astype(str) != "Overall"].copy()

    x = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(
        x - 0.18,
        data["Overlap_Coefficient"],
        width=0.36,
        label="Overlap Coefficient",
    )

    ax.bar(
        x + 0.18,
        data["Distribution_Separation"],
        width=0.36,
        label="Distribution Separation",
    )

    ax.set_title(
        "Probability Distribution Overlap and Separation",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Intersectional Group")
    ax.set_ylabel("Coefficient")

    ax.set_ylim(0, 1)

    ax.set_xticks(x)
    ax.set_xticklabels(
        format_group_labels(data["Group"]),
        fontsize=9,
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        "neural_network_probability_distribution_overlap.png"
    )


# ============================================================
# FIGURE 3: CLASS-WISE MEAN PREDICTED PROBABILITY
# ============================================================

def plot_class_mean_probabilities(df):

    data = df[df["Group"].astype(str) != "Overall"].copy()

    x = np.arange(len(data))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(
        x - width / 2,
        data["Non_Default_Mean"],
        width,
        label="Actual Non-default",
    )

    ax.bar(
        x + width / 2,
        data["Default_Mean"],
        width,
        label="Actual Default",
    )

    ax.set_title(
        "Mean Predicted Default Probability by Actual Class",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Intersectional Group")
    ax.set_ylabel("Mean Predicted Default Probability")

    ax.set_ylim(0, 1)

    ax.set_xticks(x)
    ax.set_xticklabels(
        format_group_labels(data["Group"]),
        fontsize=9,
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        "neural_network_probability_distribution_class_means.png"
    )


# ============================================================
# OVERALL SUMMARY
# ============================================================

def print_overall_summary(df):

    overall = df[
        df["Group"].astype(str) == "Overall"
    ].iloc[0]

    print("\n" + "=" * 75)
    print("OVERALL DISTRIBUTION SEPARATION SUMMARY")
    print("=" * 75)

    print(
        f"Applicants: {int(overall['Total_Applicants']):,}"
    )

    print(
        f"KS Statistic: {overall['KS_Statistic']:.6f}"
    )

    print(
        f"Wasserstein Distance: "
        f"{overall['Wasserstein_Distance']:.6f}"
    )

    print(
        f"Overlap Coefficient: "
        f"{overall['Overlap_Coefficient']:.6f}"
    )

    print(
        f"Distribution Separation: "
        f"{overall['Distribution_Separation']:.6f}"
    )

    print(
        f"Non-default Mean: "
        f"{overall['Non_Default_Mean']:.6f}"
    )

    print(
        f"Default Mean: "
        f"{overall['Default_Mean']:.6f}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    print("\nGenerating visualizations...")

    plot_distribution_distance(df)

    plot_overlap_and_separation(df)

    plot_class_mean_probabilities(df)

    print_overall_summary(df)

    print("\nVISUALIZATION COMPLETED.")
    print("Three figures generated successfully.")


if __name__ == "__main__":
    main()
