
"""
Paired Bootstrap Comparison of Neural Network Calibration Methods.

Compares Platt Scaling and Isotonic Regression using paired bootstrap
confidence intervals for Brier Score and Expected Calibration Error (ECE).

Uses the existing validation calibration split only.
The independent test set is never accessed.
"""

import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
BOOTSTRAP_ITERATIONS = 1000
N_BINS = 10

PREDICTION_FILE = "reports/neural_network_individual_predictions.csv"
OUTPUT_FILE = "reports/neural_network_paired_calibration_bootstrap.csv"


def calculate_ece(y_true, probabilities, n_bins=N_BINS):
    """Calculate Expected Calibration Error using equal-width bins."""

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for bin_index in range(n_bins):
        if bin_index == n_bins - 1:
            mask = (
                (probabilities >= bin_edges[bin_index])
                & (probabilities <= bin_edges[bin_index + 1])
            )
        else:
            mask = (
                (probabilities >= bin_edges[bin_index])
                & (probabilities < bin_edges[bin_index + 1])
            )

        if np.any(mask):
            bin_accuracy = y_true[mask].mean()
            bin_confidence = probabilities[mask].mean()

            ece += (
                mask.sum() / len(y_true)
            ) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def calculate_metrics(y_true, probabilities):
    """Calculate Brier Score and ECE."""

    return {
        "Brier_Score": brier_score_loss(y_true, probabilities),
        "ECE": calculate_ece(y_true, probabilities),
    }


def fit_calibration_models(y_fit, probabilities_fit):
    """Fit Platt Scaling and Isotonic Regression."""

    epsilon = 1e-7

    clipped = np.clip(
        probabilities_fit,
        epsilon,
        1 - epsilon,
    )

    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)

    platt_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    platt_model.fit(logits, y_fit)

    isotonic_model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    isotonic_model.fit(probabilities_fit, y_fit)

    return platt_model, isotonic_model


def transform_probabilities(
    platt_model,
    isotonic_model,
    probabilities,
):
    """Generate calibrated probabilities using both methods."""

    epsilon = 1e-7

    clipped = np.clip(
        probabilities,
        epsilon,
        1 - epsilon,
    )

    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)

    platt_probabilities = platt_model.predict_proba(logits)[:, 1]

    isotonic_probabilities = isotonic_model.predict(
        probabilities
    )

    return platt_probabilities, isotonic_probabilities


def paired_bootstrap(
    y_true,
    platt_probabilities,
    isotonic_probabilities,
):
    """
    Compare methods using identical bootstrap indices.

    Difference is defined as:

        Platt Scaling - Isotonic Regression

    Negative differences favor Platt Scaling.
    Positive differences favor Isotonic Regression.
    """

    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = len(y_true)

    brier_differences = []
    ece_differences = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = rng.integers(
            0,
            sample_size,
            size=sample_size,
        )

        y_sample = y_true[indices]

        platt_sample = platt_probabilities[indices]
        isotonic_sample = isotonic_probabilities[indices]

        platt_metrics = calculate_metrics(
            y_sample,
            platt_sample,
        )

        isotonic_metrics = calculate_metrics(
            y_sample,
            isotonic_sample,
        )

        brier_differences.append(
            platt_metrics["Brier_Score"]
            - isotonic_metrics["Brier_Score"]
        )

        ece_differences.append(
            platt_metrics["ECE"]
            - isotonic_metrics["ECE"]
        )

    return (
        np.asarray(brier_differences),
        np.asarray(ece_differences),
    )


def confidence_interval(differences):
    """Calculate percentile-based 95% confidence interval."""

    return (
        float(np.percentile(differences, 2.5)),
        float(np.percentile(differences, 97.5)),
    )


def main():

    print("=" * 75)
    print("PAIRED BOOTSTRAP CALIBRATION COMPARISON")
    print("=" * 75)

    print("\nLoading individual validation predictions...")

    predictions = pd.read_csv(PREDICTION_FILE)

    required_columns = [
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    y = predictions["Actual_Default"].to_numpy(dtype=int)

    probabilities = predictions[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predicted probabilities found.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Target must contain only binary values 0 and 1.")

    print(f"Validation predictions: {len(y):,}")

    print("\nReproducing calibration split...")

    indices = np.arange(len(y))

    fit_indices, evaluation_indices = train_test_split(
        indices,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    y_fit = y[fit_indices]
    y_evaluation = y[evaluation_indices]

    probabilities_fit = probabilities[fit_indices]
    probabilities_evaluation = probabilities[evaluation_indices]

    print(f"Calibration-fit applicants: {len(fit_indices):,}")
    print(f"Calibration-evaluation applicants: {len(evaluation_indices):,}")

    print("\nFitting calibration methods...")

    platt_model, isotonic_model = fit_calibration_models(
        y_fit,
        probabilities_fit,
    )

    print("Platt Scaling fitted.")
    print("Isotonic Regression fitted.")

    print("\nGenerating calibrated probabilities...")

    platt_probabilities, isotonic_probabilities = (
        transform_probabilities(
            platt_model,
            isotonic_model,
            probabilities_evaluation,
        )
    )

    print("\nCalculating evaluation metrics...")

    platt_metrics = calculate_metrics(
        y_evaluation,
        platt_probabilities,
    )

    isotonic_metrics = calculate_metrics(
        y_evaluation,
        isotonic_probabilities,
    )

    print("\nPlatt Scaling:")
    print(f"Brier Score: {platt_metrics['Brier_Score']:.6f}")
    print(f"ECE:         {platt_metrics['ECE']:.6f}")

    print("\nIsotonic Regression:")
    print(f"Brier Score: {isotonic_metrics['Brier_Score']:.6f}")
    print(f"ECE:         {isotonic_metrics['ECE']:.6f}")

    print("\nRunning paired bootstrap...")
    print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS:,}")

    brier_differences, ece_differences = paired_bootstrap(
        y_evaluation,
        platt_probabilities,
        isotonic_probabilities,
    )

    brier_ci = confidence_interval(brier_differences)
    ece_ci = confidence_interval(ece_differences)

    brier_difference = (
        platt_metrics["Brier_Score"]
        - isotonic_metrics["Brier_Score"]
    )

    ece_difference = (
        platt_metrics["ECE"]
        - isotonic_metrics["ECE"]
    )

    results = [
        {
            "Metric": "Brier Score",
            "Platt_Scaling": platt_metrics["Brier_Score"],
            "Isotonic_Regression": isotonic_metrics["Brier_Score"],
            "Difference_Platt_Minus_Isotonic": brier_difference,
            "CI_Lower": brier_ci[0],
            "CI_Upper": brier_ci[1],
            "Bootstrap_Iterations": BOOTSTRAP_ITERATIONS,
            "Evaluation_Samples": len(y_evaluation),
        },
        {
            "Metric": "ECE",
            "Platt_Scaling": platt_metrics["ECE"],
            "Isotonic_Regression": isotonic_metrics["ECE"],
            "Difference_Platt_Minus_Isotonic": ece_difference,
            "CI_Lower": ece_ci[0],
            "CI_Upper": ece_ci[1],
            "Bootstrap_Iterations": BOOTSTRAP_ITERATIONS,
            "Evaluation_Samples": len(y_evaluation),
        },
    ]

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 75)
    print("PAIRED BOOTSTRAP RESULTS")
    print("=" * 75)

    print(results_df.to_string(index=False))

    print("\nInterpretation:")

    for _, row in results_df.iterrows():

        lower = row["CI_Lower"]
        upper = row["CI_Upper"]

        if lower > 0:
            interpretation = (
                "Isotonic Regression has lower error "
                "in this comparison."
            )
        elif upper < 0:
            interpretation = (
                "Platt Scaling has lower error "
                "in this comparison."
            )
        else:
            interpretation = (
                "The 95% confidence interval includes zero; "
                "the paired comparison does not establish "
                "a difference at the 5% level."
            )

        print(f"\n{row['Metric']}: {interpretation}")

    print("\nSaved results:")
    print(OUTPUT_FILE)

    print("\nIndependent test set was not accessed.")

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
