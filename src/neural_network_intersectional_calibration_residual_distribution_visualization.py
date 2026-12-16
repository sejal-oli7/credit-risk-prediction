"""
Intersectional Calibration Residual Distribution Visualization
Home Credit Default Risk Prediction
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT_PATH = (
    "reports/neural_network_intersectional_calibration_"
    "residual_distribution.csv"
)

OUTPUT_DIR = Path("reports/figures")


def load_data():
    df = pd.read_csv(INPUT_PATH)

    required = [
        "Group_Type",
        "Group",
        "Mean_Residual",
        "Residual_Standard_Deviation",
        "Large_Error_Proportion",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    return df


def plot_mean_residual(df):
    selected = df[
        df["Group_Type"].isin(["Gender", "Age"])
    ].copy()

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(selected["Group"], selected["Mean_Residual"])
    ax.axhline(0, linestyle="--", linewidth=1)

    ax.set_title("Mean Prediction Residual by Gender and Age")
    ax.set_xlabel("Demographic Group")
    ax.set_ylabel("Mean Residual (Actual - Predicted)")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "neural_network_residual_mean_by_group.png",
        dpi=300
    )
    plt.close(fig)


def plot_intersectional_large_errors(df):
    selected = df[
        df["Group_Type"] == "Gender x Age"
    ].copy()

    selected = selected.sort_values("Large_Error_Proportion")

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        selected["Group"],
        selected["Large_Error_Proportion"] * 100
    )

    ax.set_title("Large Prediction Errors by Gender and Age")
    ax.set_xlabel("Applicants with |Residual| >= 0.5 (%)")
    ax.set_ylabel("Intersectional Group")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "neural_network_residual_large_error_intersectional.png",
        dpi=300
    )
    plt.close(fig)


def plot_residual_standard_deviation(df):
    selected = df[
        df["Group_Type"].isin(["Gender", "Age"])
    ].copy()

    selected = selected.sort_values(
        "Residual_Standard_Deviation"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        selected["Group"],
        selected["Residual_Standard_Deviation"]
    )

    ax.set_title("Residual Variability by Gender and Age")
    ax.set_xlabel("Residual Standard Deviation")
    ax.set_ylabel("Demographic Group")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "neural_network_residual_standard_deviation.png",
        dpi=300
    )
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    plot_mean_residual(df)
    plot_intersectional_large_errors(df)
    plot_residual_standard_deviation(df)

    print("Residual visualizations generated successfully.")

    for path in sorted(
        OUTPUT_DIR.glob("neural_network_residual_*.png")
    ):
        print(path)


if __name__ == "__main__":
    main()
