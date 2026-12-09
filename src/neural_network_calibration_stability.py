
"""
Neural Network Calibration Stability Analysis.

Compares Platt Scaling and Isotonic Regression across multiple
stratified random calibration splits.

Uses existing validation predictions only.
The independent test set is never accessed.
"""

import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split


PREDICTION_FILE = "reports/neural_network_individual_predictions.csv"

OUTPUT_FILE = "reports/neural_network_calibration_stability.csv"
SUMMARY_FILE = "reports/neural_network_calibration_stability_summary.csv"

RANDOM_STATES = [42, 43, 44, 45, 46]

N_BINS = 10
EPSILON = 1e-7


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

            observed_rate = y_true[mask].mean()
            mean_probability = probabilities[mask].mean()

            ece += (
                mask.sum() / len(y_true)
            ) * abs(observed_rate - mean_probability)

    return float(ece)


def fit_calibration_models(y_fit, probabilities_fit):
    """Fit Platt Scaling and Isotonic Regression."""

    clipped = np.clip(
        probabilities_fit,
        EPSILON,
        1 - EPSILON,
    )

    logits = np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)

    platt_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    platt_model.fit(logits, y_fit)

    isotonic_model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    isotonic_model.fit(
        probabilities_fit,
        y_fit,
    )

    return platt_model, isotonic_model


def generate_calibrated_probabilities(
    platt_model,
    isotonic_model,
    probabilities,
):
    """Generate calibrated probabilities from both methods."""

    clipped = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    logits = np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)

    platt_probabilities = platt_model.predict_proba(
        logits
    )[:, 1]

    isotonic_probabilities = isotonic_model.predict(
        probabilities
    )

    return platt_probabilities, isotonic_probabilities


def evaluate_method(y_true, probabilities):
    """Calculate calibration evaluation metrics."""

    return {
        "Brier_Score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "ECE": calculate_ece(
            y_true,
            probabilities,
        ),
        "Mean_Predicted_Probability": float(
            np.mean(probabilities)
        ),
        "Actual_Default_Rate": float(
            np.mean(y_true)
        ),
    }


def main():

    print("=" * 75)
    print("NEURAL NETWORK CALIBRATION STABILITY ANALYSIS")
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

    y = predictions[
        "Actual_Default"
    ].to_numpy(dtype=int)

    probabilities = predictions[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite predicted probabilities found."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            "Target must contain only binary values 0 and 1."
        )

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    print(f"Validation predictions: {len(y):,}")
    print(f"Random splits: {len(RANDOM_STATES)}")

    results = []

    for split_number, random_state in enumerate(
        RANDOM_STATES,
        start=1,
    ):

        print("\n" + "-" * 75)
        print(
            f"SPLIT {split_number}/{len(RANDOM_STATES)} "
            f"(random_state={random_state})"
        )
        print("-" * 75)

        indices = np.arange(len(y))

        fit_indices, evaluation_indices = train_test_split(
            indices,
            test_size=0.50,
            random_state=random_state,
            stratify=y,
        )

        y_fit = y[fit_indices]
        y_evaluation = y[evaluation_indices]

        probabilities_fit = probabilities[fit_indices]
        probabilities_evaluation = probabilities[evaluation_indices]

        print(
            f"Calibration-fit applicants: {len(fit_indices):,}"
        )
        print(
            f"Calibration-evaluation applicants: "
            f"{len(evaluation_indices):,}"
        )

        print("\nFitting calibration models...")

        platt_model, isotonic_model = fit_calibration_models(
            y_fit,
            probabilities_fit,
        )

        print("Platt Scaling fitted.")
        print("Isotonic Regression fitted.")

        platt_probabilities, isotonic_probabilities = (
            generate_calibrated_probabilities(
                platt_model,
                isotonic_model,
                probabilities_evaluation,
            )
        )

        print("\nEvaluating calibration methods...")

        original_metrics = evaluate_method(
            y_evaluation,
            probabilities_evaluation,
        )

        platt_metrics = evaluate_method(
            y_evaluation,
            platt_probabilities,
        )

        isotonic_metrics = evaluate_method(
            y_evaluation,
            isotonic_probabilities,
        )

        method_results = {
            "Original": original_metrics,
            "Platt_Scaling": platt_metrics,
            "Isotonic_Regression": isotonic_metrics,
        }

        for method, metrics in method_results.items():

            results.append({
                "Split": split_number,
                "Random_State": random_state,
                "Method": method,
                "Evaluation_Samples": len(y_evaluation),
                **metrics,
            })

            print(
                f"{method}: "
                f"Brier={metrics['Brier_Score']:.6f}, "
                f"ECE={metrics['ECE']:.6f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 75)
    print("CALIBRATION STABILITY SUMMARY")
    print("=" * 75)

    summary_df = (
        results_df
        .groupby("Method")
        .agg(
            Splits=("Split", "count"),

            Brier_Mean=("Brier_Score", "mean"),
            Brier_Std=("Brier_Score", "std"),
            Brier_Min=("Brier_Score", "min"),
            Brier_Max=("Brier_Score", "max"),

            ECE_Mean=("ECE", "mean"),
            ECE_Std=("ECE", "std"),
            ECE_Min=("ECE", "min"),
            ECE_Max=("ECE", "max"),

            Mean_Predicted_Probability=(
                "Mean_Predicted_Probability",
                "mean",
            ),

            Actual_Default_Rate=(
                "Actual_Default_Rate",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n" + "=" * 75)
    print("STABILITY INTERPRETATION")
    print("=" * 75)

    for _, row in summary_df.iterrows():

        print(f"\n{row['Method']}:")

        print(
            f"Brier Score mean: {row['Brier_Mean']:.6f}, "
            f"std: {row['Brier_Std']:.6f}"
        )

        print(
            f"ECE mean: {row['ECE_Mean']:.6f}, "
            f"std: {row['ECE_Std']:.6f}"
        )

    print("\nLower standard deviation indicates less variation")
    print("across these particular random calibration splits.")

    print("\nSaved reports:")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)

    print("\nIndependent test set was not accessed.")
    print("\nCalibration stability analysis completed successfully.")


if __name__ == "__main__":
    main()
