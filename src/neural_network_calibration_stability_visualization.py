"""
Visualize neural network calibration stability across five random splits.

Outputs:
- Brier Score stability chart
- ECE stability chart
- Platt vs Isotonic comparison chart
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "reports" / "neural_network_calibration_stability.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    data = pd.read_csv(INPUT_FILE)

    required = {
        "Random_State",
        "Method",
        "Brier_Score",
        "ECE",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if len(data) != 15:
        raise ValueError(f"Expected 15 rows, found {len(data)}")

    if data[list(required)].isnull().any().any():
        raise ValueError("Required columns contain missing values.")

    return data


def plot_metric(data, metric, title, filename, calibrated_only=False):
    methods = [
        "Original",
        "Platt_Scaling",
        "Isotonic_Regression",
    ]

    labels = {
        "Original": "Original",
        "Platt_Scaling": "Platt Scaling",
        "Isotonic_Regression": "Isotonic Regression",
    }

    if calibrated_only:
        methods = ["Platt_Scaling", "Isotonic_Regression"]

    fig, ax = plt.subplots(figsize=(10, 6))

    for method in methods:
        subset = data[data["Method"] == method].sort_values(
            "Random_State"
        )

        ax.plot(
            subset["Random_State"],
            subset[metric],
            marker="o",
            linewidth=2,
            markersize=7,
            label=labels[method],
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Random State")
    ax.set_ylabel(f"{metric} (Lower is Better)")
    ax.set_xticks(sorted(data["Random_State"].unique()))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()

    output = OUTPUT_DIR / filename
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def plot_calibrated_comparison(data):
    calibrated = data[
        data["Method"].isin(
            ["Platt_Scaling", "Isotonic_Regression"]
        )
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    labels = {
        "Platt_Scaling": "Platt Scaling",
        "Isotonic_Regression": "Isotonic Regression",
    }

    for ax, metric, title in [
        (axes[0], "Brier_Score", "Brier Score"),
        (axes[1], "ECE", "Expected Calibration Error"),
    ]:
        for method in ["Platt_Scaling", "Isotonic_Regression"]:
            subset = calibrated[
                calibrated["Method"] == method
            ].sort_values("Random_State")

            ax.plot(
                subset["Random_State"],
                subset[metric],
                marker="o",
                linewidth=2,
                markersize=7,
                label=labels[method],
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Random State")
        ax.set_ylabel("Lower is Better")
        ax.set_xticks(sorted(data["Random_State"].unique()))
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    fig.suptitle(
        "Platt vs Isotonic Calibration Stability",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_calibration_stability_comparison.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def main():
    print("=" * 65)
    print("NEURAL NETWORK CALIBRATION STABILITY VISUALIZATION")
    print("=" * 65)

    data = load_data()

    print(f"Loaded records: {len(data)}")
    print(f"Random states: {sorted(data['Random_State'].unique())}")

    plot_metric(
        data,
        "Brier_Score",
        "Neural Network Brier Score Stability",
        "neural_network_calibration_brier_stability.png",
    )

    plot_metric(
        data,
        "ECE",
        "Neural Network ECE Stability",
        "neural_network_calibration_ece_stability.png",
    )

    plot_calibrated_comparison(data)

    print("\nAll three visualizations generated successfully.")


if __name__ == "__main__":
    main()
