
"""
Neural Network Probability Calibration Comparison
Home Credit Default Risk Prediction

Methods:
1. Original uncalibrated probabilities
2. Platt Scaling (sigmoid calibration)
3. Isotonic Regression

The existing validation predictions are split into:
- Calibration-fit subset
- Calibration-evaluation subset

The independent test set is never used.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split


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

METRICS_FILE = (
    REPORT_DIR / "neural_network_calibration_comparison.csv"
)

BINS_FILE = (
    REPORT_DIR / "neural_network_calibration_comparison_bins.csv"
)

CURVE_FILE = (
    FIGURE_DIR / "neural_network_calibration_comparison.png"
)

DISTRIBUTION_FILE = (
    FIGURE_DIR / "neural_network_calibrated_probability_distribution.png"
)

TEST_SIZE = 0.50
RANDOM_STATE = 42
N_BINS = 10
EPSILON = 1e-7


# ---------------------------------------------------------
# Load and validate predictions
# ---------------------------------------------------------

def load_data():
    print("Loading existing validation predictions...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if data[required_columns].isnull().any().any():
        raise ValueError("Missing values detected.")

    if data["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    y = data["Actual_Default"].astype(int).to_numpy()
    probabilities = data["Predicted_Probability"].astype(float).to_numpy()

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values detected.")

    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    if len(np.unique(y)) != 2:
        raise ValueError("Both target classes must be present.")

    print(f"Total validation predictions: {len(data):,}")
    print(f"Actual default rate: {y.mean():.4f}")

    return data, y, probabilities


# ---------------------------------------------------------
# Split validation predictions
# ---------------------------------------------------------

def split_validation_data(data, y, probabilities):
    print("\nSplitting validation predictions...")

    indices = np.arange(len(data))

    fit_indices, evaluation_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    fit_y = y[fit_indices]
    evaluation_y = y[evaluation_indices]

    fit_probabilities = probabilities[fit_indices]
    evaluation_probabilities = probabilities[evaluation_indices]

    fit_ids = set(data.iloc[fit_indices]["Applicant_ID"])
    evaluation_ids = set(data.iloc[evaluation_indices]["Applicant_ID"])

    if fit_ids.intersection(evaluation_ids):
        raise ValueError("Applicant overlap detected between subsets.")

    print(f"Calibration-fit records: {len(fit_indices):,}")
    print(f"Calibration-evaluation records: {len(evaluation_indices):,}")

    print(
        "Fit default rate: "
        f"{fit_y.mean():.4f}"
    )
    print(
        "Evaluation default rate: "
        f"{evaluation_y.mean():.4f}"
    )

    return (
        fit_y,
        fit_probabilities,
        evaluation_y,
        evaluation_probabilities,
    )


# ---------------------------------------------------------
# Fit calibration methods
# ---------------------------------------------------------

def fit_calibrators(
    fit_y,
    fit_probabilities,
    evaluation_probabilities,
):
    print("\nFitting calibration methods...")

    # Platt Scaling:
    # Apply logistic regression to the logit-transformed
    # original predicted probabilities.

    fit_logits = np.log(
        np.clip(fit_probabilities, EPSILON, 1 - EPSILON)
        /
        (1 - np.clip(fit_probabilities, EPSILON, 1 - EPSILON))
    ).reshape(-1, 1)

    evaluation_logits = np.log(
        np.clip(evaluation_probabilities, EPSILON, 1 - EPSILON)
        /
        (1 - np.clip(evaluation_probabilities, EPSILON, 1 - EPSILON))
    ).reshape(-1, 1)

    platt_model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    platt_model.fit(fit_logits, fit_y)

    platt_probabilities = platt_model.predict_proba(
        evaluation_logits
    )[:, 1]

    print("Platt Scaling fitted successfully.")

    # Isotonic Regression:
    # Learn a monotonic mapping from original probability
    # to observed default likelihood.

    isotonic_model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    isotonic_model.fit(
        fit_probabilities,
        fit_y,
    )

    isotonic_probabilities = isotonic_model.predict(
        evaluation_probabilities
    )

    print("Isotonic Regression fitted successfully.")

    return {
        "Original": evaluation_probabilities,
        "Platt_Scaling": platt_probabilities,
        "Isotonic_Regression": isotonic_probabilities,
    }


# ---------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------

def calculate_ece(y_true, probabilities):
    frame = pd.DataFrame(
        {
            "Actual": y_true,
            "Probability": probabilities,
        }
    )

    frame["Bin"] = pd.qcut(
        frame["Probability"],
        q=N_BINS,
        labels=False,
        duplicates="drop",
    )

    grouped = frame.groupby("Bin", observed=True)

    bin_metrics = grouped.agg(
        Applicant_Count=("Actual", "size"),
        Mean_Predicted_Probability=("Probability", "mean"),
        Observed_Default_Rate=("Actual", "mean"),
        Minimum_Probability=("Probability", "min"),
        Maximum_Probability=("Probability", "max"),
    ).reset_index()

    bin_metrics["Bin"] = bin_metrics["Bin"] + 1

    bin_metrics["Absolute_Calibration_Gap"] = (
        bin_metrics["Mean_Predicted_Probability"]
        - bin_metrics["Observed_Default_Rate"]
    ).abs()

    weights = bin_metrics["Applicant_Count"] / len(y_true)

    ece = np.sum(
        weights * bin_metrics["Absolute_Calibration_Gap"]
    )

    return ece, bin_metrics


def evaluate_methods(y_true, predictions):
    print("\nEvaluating calibration methods...")

    metric_records = []
    bin_records = []

    for method_name, probabilities in predictions.items():
        clipped = np.clip(
            probabilities,
            EPSILON,
            1 - EPSILON,
        )

        brier = brier_score_loss(
            y_true,
            probabilities,
        )

        cross_entropy = log_loss(
            y_true,
            clipped,
            labels=[0, 1],
        )

        ece, bins = calculate_ece(
            y_true,
            probabilities,
        )

        metric_records.append(
            {
                "Method": method_name,
                "Evaluation_Applicants": len(y_true),
                "Actual_Default_Rate": y_true.mean(),
                "Mean_Predicted_Probability": probabilities.mean(),
                "Brier_Score": brier,
                "Log_Loss": cross_entropy,
                "Expected_Calibration_Error": ece,
            }
        )

        bins.insert(0, "Method", method_name)
        bin_records.append(bins)

    metrics = pd.DataFrame(metric_records)

    bins_report = pd.concat(
        bin_records,
        ignore_index=True,
    )

    metrics = metrics.sort_values(
        "Brier_Score"
    ).reset_index(drop=True)

    metrics.to_csv(
        METRICS_FILE,
        index=False,
        float_format="%.8f",
    )

    bins_report.to_csv(
        BINS_FILE,
        index=False,
        float_format="%.8f",
    )

    print(f"Saved: {METRICS_FILE}")
    print(f"Saved: {BINS_FILE}")

    return metrics, bins_report


# ---------------------------------------------------------
# Calibration curve visualization
# ---------------------------------------------------------

def generate_calibration_curve(bins_report):
    print("\nGenerating calibration comparison curve...")

    plt.figure(figsize=(10, 8))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration",
    )

    for method_name in bins_report["Method"].unique():
        method_bins = bins_report[
            bins_report["Method"] == method_name
        ]

        plt.plot(
            method_bins["Mean_Predicted_Probability"],
            method_bins["Observed_Default_Rate"],
            marker="o",
            linewidth=2,
            label=method_name.replace("_", " "),
        )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Default Rate")
    plt.title("Neural Network Calibration Method Comparison")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CURVE_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {CURVE_FILE}")


# ---------------------------------------------------------
# Probability distribution visualization
# ---------------------------------------------------------

def generate_probability_distribution(predictions):
    print("\nGenerating probability distribution comparison...")

    plt.figure(figsize=(10, 6))

    for method_name, probabilities in predictions.items():
        plt.hist(
            probabilities,
            bins=30,
            alpha=0.4,
            label=method_name.replace("_", " "),
        )

    plt.xlabel("Predicted Default Probability")
    plt.ylabel("Number of Applicants")
    plt.title("Original vs Calibrated Probability Distribution")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        DISTRIBUTION_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {DISTRIBUTION_FILE}")


# ---------------------------------------------------------
# Display comparison
# ---------------------------------------------------------

def display_results(metrics):
    print("\n" + "=" * 85)
    print("NEURAL NETWORK CALIBRATION COMPARISON RESULTS")
    print("=" * 85)

    print(
        metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nMetric interpretation:")
    print("- Lower Brier Score is better.")
    print("- Lower Log Loss is better.")
    print("- Lower ECE indicates smaller calibration gaps.")

    best_brier = metrics.loc[
        metrics["Brier_Score"].idxmin(),
        "Method",
    ]

    best_ece = metrics.loc[
        metrics["Expected_Calibration_Error"].idxmin(),
        "Method",
    ]

    print(f"\nLowest Brier Score: {best_brier}")
    print(f"Lowest ECE: {best_ece}")

    print("\nNote:")
    print(
        "These are internal validation experiments. "
        "The evaluation subset is separate from calibrator fitting, "
        "but the original validation dataset has been used in earlier "
        "model development and analysis."
    )

    print("The independent test set remains untouched.")

    print("\n" + "=" * 85)
    print("CALIBRATION COMPARISON COMPLETED")
    print("=" * 85)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    REPORT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)

    data, y, probabilities = load_data()

    (
        fit_y,
        fit_probabilities,
        evaluation_y,
        evaluation_probabilities,
    ) = split_validation_data(
        data,
        y,
        probabilities,
    )

    calibrated_predictions = fit_calibrators(
        fit_y,
        fit_probabilities,
        evaluation_probabilities,
    )

    metrics, bins_report = evaluate_methods(
        evaluation_y,
        calibrated_predictions,
    )

    generate_calibration_curve(bins_report)

    generate_probability_distribution(
        calibrated_predictions
    )

    display_results(metrics)


if __name__ == "__main__":
    main()
