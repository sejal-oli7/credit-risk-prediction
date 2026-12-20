"""
Decision Curve Analysis (DCA)
Home Credit Default Risk Prediction.

Validation-only evaluation. Independent test data is not accessed.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


INPUT_FILE = Path("reports/neural_network_individual_predictions.csv")
OUTPUT_FILE = Path("reports/neural_network_decision_curve_analysis.csv")
SUMMARY_FILE = Path("reports/neural_network_decision_curve_summary.csv")
AUDIT_FILE = Path("reports/neural_network_decision_curve_audit.csv")
FIGURE_FILE = Path("reports/figures/neural_network_decision_curve_analysis.png")
ZOOMED_FIGURE_FILE = Path("reports/figures/neural_network_decision_curve_analysis_zoomed.png")


def calculate_net_benefit(y_true, y_pred, threshold):

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    total = len(y_true)
    odds = threshold / (1 - threshold)

    net_benefit = (tp / total) - (fp / total) * odds

    return {
        "True_Positives": int(tp),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Negatives": int(tn),
        "Net_Benefit": net_benefit
    }


def main():

    print("=" * 75)
    print("NEURAL NETWORK DECISION CURVE ANALYSIS")
    print("=" * 75)

    print("\nLoading validation predictions...")
    df = pd.read_csv(INPUT_FILE)

    required = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability"
    ]

    if not all(column in df.columns for column in required):
        raise ValueError("Required columns are missing.")

    if df[required].isna().any().any():
        raise ValueError("Missing values detected.")

    y_true = df["Actual_Default"].to_numpy(dtype=int)
    probabilities = df["Predicted_Probability"].to_numpy(dtype=float)

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Actual_Default must contain only 0 and 1.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values detected.")

    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    total = len(y_true)
    prevalence = np.mean(y_true)

    print("\n========== DATA SUMMARY ==========")
    print("Validation applicants:", total)
    print("Actual defaults:", int(np.sum(y_true == 1)))
    print("Non-defaults:", int(np.sum(y_true == 0)))
    print("Default prevalence:", round(prevalence, 6))

    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    results = []

    print("\nEvaluating decision thresholds...")

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        metrics = calculate_net_benefit(
            y_true,
            predictions,
            threshold
        )

        odds = threshold / (1 - threshold)

        treat_all_nb = prevalence - (1 - prevalence) * odds

        results.append({
            "Threshold_Probability": threshold,
            "Net_Benefit_Neural_Network": metrics["Net_Benefit"],
            "Net_Benefit_Treat_All": treat_all_nb,
            "Net_Benefit_Treat_None": 0.0,
            "True_Positives": metrics["True_Positives"],
            "False_Positives": metrics["False_Positives"],
            "False_Negatives": metrics["False_Negatives"],
            "True_Negatives": metrics["True_Negatives"],
            "Flagged_Applicants": (
                metrics["True_Positives"] +
                metrics["False_Positives"]
            )
        })

    results_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_FILE, index=False)

    better_than_all = (
        results_df["Net_Benefit_Neural_Network"] >
        results_df["Net_Benefit_Treat_All"]
    )

    better_than_none = (
        results_df["Net_Benefit_Neural_Network"] >
        results_df["Net_Benefit_Treat_None"]
    )

    better_than_both = better_than_all & better_than_none

    valid_thresholds = results_df.loc[
        better_than_both,
        "Threshold_Probability"
    ]

    summary = pd.DataFrame([{
        "Validation_Applicants": total,
        "Default_Prevalence": prevalence,
        "Thresholds_Evaluated": len(thresholds),
        "Thresholds_Better_Than_Both": int(better_than_both.sum()),
        "Proportion_Thresholds_Better_Than_Both": float(
            better_than_both.mean()
        ),
        "Minimum_Threshold_Better_Than_Both": (
            valid_thresholds.min()
            if not valid_thresholds.empty else np.nan
        ),
        "Maximum_Threshold_Better_Than_Both": (
            valid_thresholds.max()
            if not valid_thresholds.empty else np.nan
        )
    }])

    summary.to_csv(SUMMARY_FILE, index=False)

    audit = pd.DataFrame([{
        "Evaluation_Dataset": "Neural Network validation predictions",
        "Input_File": str(INPUT_FILE),
        "Validation_Applicants": total,
        "Positive_Examples": int(np.sum(y_true == 1)),
        "Negative_Examples": int(np.sum(y_true == 0)),
        "Missing_Values": 0,
        "Independent_Test_Set_Accessed": False,
        "Threshold_Start": thresholds.min(),
        "Threshold_End": thresholds.max(),
        "Threshold_Step": 0.01,
        "Threshold_Count": len(thresholds),
        "Strategies_Compared": "Neural Network; Treat All; Treat None"
    }])

    audit.to_csv(AUDIT_FILE, index=False)

    plt.figure(figsize=(12, 7))

    plt.plot(
        thresholds,
        results_df["Net_Benefit_Neural_Network"],
        label="Neural Network",
        linewidth=2.5
    )

    plt.plot(
        thresholds,
        results_df["Net_Benefit_Treat_All"],
        label="Treat All",
        linestyle="--",
        linewidth=2
    )

    plt.plot(
        thresholds,
        results_df["Net_Benefit_Treat_None"],
        label="Treat None",
        linestyle=":",
        linewidth=2
    )

    plt.axhline(y=0, linewidth=0.8, alpha=0.5)
    plt.xlabel("Threshold Probability")
    plt.ylabel("Net Benefit")
    plt.title("Decision Curve Analysis - Neural Network")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight")
    plt.close()

    # Zoomed decision curve for the low-threshold region.
    zoom = results_df[
        results_df["Threshold_Probability"].between(0.01, 0.12)
    ]

    plt.figure(figsize=(12, 7))

    plt.plot(
        zoom["Threshold_Probability"],
        zoom["Net_Benefit_Neural_Network"],
        label="Neural Network",
        linewidth=2.5
    )

    plt.plot(
        zoom["Threshold_Probability"],
        zoom["Net_Benefit_Treat_All"],
        label="Treat All",
        linestyle="--",
        linewidth=2
    )

    plt.plot(
        zoom["Threshold_Probability"],
        zoom["Net_Benefit_Treat_None"],
        label="Treat None",
        linestyle=":",
        linewidth=2
    )

    plt.axhline(y=0, linewidth=0.8, alpha=0.5)
    plt.xlabel("Threshold Probability")
    plt.ylabel("Net Benefit")
    plt.title("Decision Curve Analysis - Low Threshold Region")
    plt.xlim(0.01, 0.12)
    plt.ylim(-0.05, 0.08)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(ZOOMED_FIGURE_FILE, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n========== DCA SUMMARY ==========")
    print(summary.to_string(index=False))

    print("\n========== OUTPUT FILES ==========")
    print("Decision curves:", OUTPUT_FILE)
    print("Summary:", SUMMARY_FILE)
    print("Audit:", AUDIT_FILE)
    print("Visualization:", FIGURE_FILE)

    print("\nIndependent test set was not accessed.")
    print(
        "Note: This is an illustrative decision-utility analysis, "
        "not a validated lending policy."
    )


if __name__ == "__main__":
    main()
