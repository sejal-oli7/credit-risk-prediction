
"""
Neural Network Probability Calibration Analysis
Home Credit Default Risk Prediction

Uses existing validation predictions only.
No model retraining and no independent test-set usage.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "neural_network_individual_predictions.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

BIN_REPORT = REPORT_DIR / "neural_network_calibration_bins.csv"
SUMMARY_REPORT = REPORT_DIR / "neural_network_calibration_summary.csv"

CALIBRATION_PLOT = (
    FIGURE_DIR / "neural_network_calibration_curve.png"
)

DISTRIBUTION_PLOT = (
    FIGURE_DIR / "neural_network_probability_distribution.png"
)

N_BINS = 10
EPSILON = 1e-7


# ---------------------------------------------------------
# Load and validate data
# ---------------------------------------------------------

def load_validation_predictions():
    print("Loading validation prediction records...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Validation prediction file is empty.")

    if data[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in required prediction columns."
        )

    if data["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    actual = data["Actual_Default"].astype(int)
    probabilities = data["Predicted_Probability"].astype(float)

    if not actual.isin([0, 1]).all():
        raise ValueError("Actual_Default must contain only 0 and 1.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predicted probabilities detected.")

    if not probabilities.between(0, 1).all():
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    data["Actual_Default"] = actual
    data["Predicted_Probability"] = probabilities

    print(f"Validation records: {len(data):,}")
    print("Input validation successful.")

    return data


# ---------------------------------------------------------
# Calculate calibration bins
# ---------------------------------------------------------

def calculate_calibration_bins(data):
    print("\nCalculating probability calibration bins...")

    sorted_data = data.sort_values(
        "Predicted_Probability"
    ).reset_index(drop=True)

    number_of_bins = min(N_BINS, len(sorted_data))

    # Equal-frequency bins: each bin contains approximately
    # the same number of applicants.
    bin_indices = np.array_split(
        np.arange(len(sorted_data)),
        number_of_bins,
    )

    records = []

    for bin_number, indices in enumerate(bin_indices, start=1):
        bin_data = sorted_data.iloc[indices]

        mean_predicted = bin_data[
            "Predicted_Probability"
        ].mean()

        observed_default_rate = bin_data[
            "Actual_Default"
        ].mean()

        absolute_gap = abs(
            mean_predicted - observed_default_rate
        )

        records.append(
            {
                "Bin": bin_number,
                "Applicant_Count": len(bin_data),
                "Minimum_Probability": bin_data[
                    "Predicted_Probability"
                ].min(),
                "Maximum_Probability": bin_data[
                    "Predicted_Probability"
                ].max(),
                "Mean_Predicted_Probability": mean_predicted,
                "Observed_Default_Rate": observed_default_rate,
                "Absolute_Calibration_Gap": absolute_gap,
            }
        )

    calibration_bins = pd.DataFrame(records)

    calibration_bins.to_csv(
        BIN_REPORT,
        index=False,
        float_format="%.8f",
    )

    print(f"Saved calibration bins: {BIN_REPORT}")

    return calibration_bins


# ---------------------------------------------------------
# Calculate overall calibration metrics
# ---------------------------------------------------------

def calculate_calibration_metrics(data, calibration_bins):
    print("\nCalculating overall calibration metrics...")

    actual = data["Actual_Default"].to_numpy()

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy()

    clipped_probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    brier = brier_score_loss(
        actual,
        probabilities,
    )

    cross_entropy = log_loss(
        actual,
        clipped_probabilities,
        labels=[0, 1],
    )

    # Expected Calibration Error (ECE):
    # Weighted average of absolute gaps between
    # predicted probability and observed default rate.
    bin_weights = (
        calibration_bins["Applicant_Count"]
        / len(data)
    )

    ece = np.sum(
        bin_weights
        * calibration_bins["Absolute_Calibration_Gap"]
    )

    mce = calibration_bins[
        "Absolute_Calibration_Gap"
    ].max()

    overall_default_rate = actual.mean()
    mean_predicted_probability = probabilities.mean()

    overall_gap = abs(
        mean_predicted_probability - overall_default_rate
    )

    metrics = {
        "Validation_Applicants": len(data),
        "Actual_Default_Rate": overall_default_rate,
        "Mean_Predicted_Probability": mean_predicted_probability,
        "Overall_Probability_Gap": overall_gap,
        "Brier_Score": brier,
        "Log_Loss": cross_entropy,
        "Expected_Calibration_Error": ece,
        "Maximum_Calibration_Error": mce,
        "Number_of_Bins": len(calibration_bins),
    }

    summary = pd.DataFrame([metrics])

    summary.to_csv(
        SUMMARY_REPORT,
        index=False,
        float_format="%.8f",
    )

    print(f"Saved calibration summary: {SUMMARY_REPORT}")

    return metrics


# ---------------------------------------------------------
# Generate reliability diagram
# ---------------------------------------------------------

def generate_calibration_plot(calibration_bins):
    print("\nGenerating calibration curve...")

    predicted = calibration_bins[
        "Mean_Predicted_Probability"
    ]

    observed = calibration_bins[
        "Observed_Default_Rate"
    ]

    plt.figure(figsize=(9, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration",
    )

    plt.plot(
        predicted,
        observed,
        marker="o",
        linewidth=2,
        markersize=7,
        label="Neural Network",
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Default Rate")
    plt.title("Neural Network Probability Calibration")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CALIBRATION_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {CALIBRATION_PLOT}")


# ---------------------------------------------------------
# Generate probability distribution plot
# ---------------------------------------------------------

def generate_probability_distribution(data):
    print("\nGenerating probability distribution...")

    probabilities = data[
        "Predicted_Probability"
    ]

    plt.figure(figsize=(10, 6))

    plt.hist(
        probabilities,
        bins=30,
        edgecolor="black",
        alpha=0.75,
    )

    plt.xlabel("Predicted Default Probability")
    plt.ylabel("Number of Applicants")
    plt.title("Neural Network Predicted Probability Distribution")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        DISTRIBUTION_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {DISTRIBUTION_PLOT}")


# ---------------------------------------------------------
# Display results
# ---------------------------------------------------------

def display_results(metrics, calibration_bins):
    print("\n" + "=" * 75)
    print("NEURAL NETWORK PROBABILITY CALIBRATION RESULTS")
    print("=" * 75)

    print(f"Validation applicants:       {metrics['Validation_Applicants']:,}")
    print(f"Actual default rate:         {metrics['Actual_Default_Rate']:.4f}")
    print(
        "Mean predicted probability: "
        f"{metrics['Mean_Predicted_Probability']:.4f}"
    )
    print(
        "Overall probability gap:    "
        f"{metrics['Overall_Probability_Gap']:.4f}"
    )
    print(f"Brier Score:                 {metrics['Brier_Score']:.6f}")
    print(f"Log Loss:                    {metrics['Log_Loss']:.6f}")
    print(
        "Expected Calibration Error: "
        f"{metrics['Expected_Calibration_Error']:.6f}"
    )
    print(
        "Maximum Calibration Error:  "
        f"{metrics['Maximum_Calibration_Error']:.6f}"
    )

    print("\nCalibration Bin Comparison:")
    print(
        calibration_bins[
            [
                "Bin",
                "Applicant_Count",
                "Mean_Predicted_Probability",
                "Observed_Default_Rate",
                "Absolute_Calibration_Gap",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("CALIBRATION ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 75)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    REPORT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)

    data = load_validation_predictions()

    calibration_bins = calculate_calibration_bins(data)

    metrics = calculate_calibration_metrics(
        data,
        calibration_bins,
    )

    generate_calibration_plot(calibration_bins)

    generate_probability_distribution(data)

    display_results(
        metrics,
        calibration_bins,
    )


if __name__ == "__main__":
    main()
