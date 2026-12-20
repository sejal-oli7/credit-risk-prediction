"""
Neural Network Prevalence-Shift Stress Testing.

Evaluates hypothetical changes in default prevalence under a
label-shift assumption: class-conditional score distributions
remain unchanged while the class prior changes.

Two approaches are evaluated separately:
1. Importance-weighted evaluation at the original fixed threshold.
2. Prior-probability adjustment followed by weighted evaluation.

Uses validation predictions only.
The independent test set is never accessed.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_prevalence_shift_stress_testing.csv"
)

AUDIT_PATH = Path(
    "reports/neural_network_prevalence_shift_stress_testing_audit.csv"
)

FIGURE_DIR = Path("reports/figures")

FIXED_THRESHOLD = 0.654183

TARGET_PREVALENCE_SCENARIOS = [
    0.02,
    0.04,
    0.06,
    0.10,
    0.12,
    0.15,
    0.20,
]

EPSILON = 1e-12


# ============================================================
# AUDIT AND VALIDATION
# ============================================================

AUDIT_RECORDS = []


def add_audit(check, status, details):
    AUDIT_RECORDS.append({
        "Check": check,
        "Status": status,
        "Details": details,
    })


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_predictions():

    require(
        PREDICTIONS_PATH.exists(),
        f"Predictions file not found: {PREDICTIONS_PATH}",
    )

    data = pd.read_csv(PREDICTIONS_PATH)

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

    require(
        not missing_columns,
        f"Missing required columns: {missing_columns}",
    )

    require(
        len(data) > 0,
        "Predictions file contains no records.",
    )

    require(
        data["Applicant_ID"].notna().all(),
        "Missing applicant IDs detected.",
    )

    require(
        data["Applicant_ID"].is_unique,
        "Duplicate applicant IDs detected.",
    )

    require(
        data["Actual_Default"].notna().all(),
        "Missing target labels detected.",
    )

    require(
        data["Predicted_Probability"].notna().all(),
        "Missing predicted probabilities detected.",
    )

    labels = data["Actual_Default"].to_numpy()

    require(
        set(np.unique(labels)).issubset({0, 1}),
        "Actual_Default must contain only binary values 0 and 1.",
    )

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(probabilities).all(),
        "Non-finite predicted probabilities detected.",
    )

    require(
        np.all((probabilities >= 0) & (probabilities <= 1)),
        "Predicted probabilities must be within [0, 1].",
    )

    data["Actual_Default"] = data[
        "Actual_Default"
    ].astype(int)

    source_prevalence = float(
        data["Actual_Default"].mean()
    )

    require(
        0 < source_prevalence < 1,
        "Both default and non-default applicants are required.",
    )

    add_audit(
        "Input file",
        "PASS",
        f"Loaded {len(data)} validation prediction records.",
    )

    add_audit(
        "Applicant ID uniqueness",
        "PASS",
        "All applicant IDs are present and unique.",
    )

    add_audit(
        "Binary target validation",
        "PASS",
        "Target contains only 0 and 1.",
    )

    add_audit(
        "Probability validation",
        "PASS",
        "All probabilities are finite and within [0, 1].",
    )

    add_audit(
        "Independent test-set isolation",
        "PASS",
        "Only the validation prediction CSV was accessed.",
    )

    add_audit(
        "Source prevalence",
        "PASS",
        f"Observed validation prevalence={source_prevalence:.6f}.",
    )

    return data, source_prevalence


# ============================================================
# IMPORTANCE WEIGHTS
# ============================================================

def calculate_importance_weights(
    labels,
    source_prevalence,
    target_prevalence,
):
    """
    Reweight observations to represent a new class prior.

    Default weight:
        target prevalence / source prevalence

    Non-default weight:
        (1 - target prevalence) / (1 - source prevalence)
    """

    default_weight = (
        target_prevalence / source_prevalence
    )

    non_default_weight = (
        (1 - target_prevalence)
        / (1 - source_prevalence)
    )

    weights = np.where(
        labels == 1,
        default_weight,
        non_default_weight,
    )

    return weights


# ============================================================
# PRIOR-PROBABILITY ADJUSTMENT
# ============================================================

def adjust_probabilities(
    probabilities,
    source_prevalence,
    target_prevalence,
):
    """
    Apply prior-probability adjustment under label shift.

    p_target =
        p_source * (target/source)
        -----------------------------------------------
        p_source * (target/source)
        + (1-p_source) * ((1-target)/(1-source))
    """

    default_factor = (
        target_prevalence / source_prevalence
    )

    non_default_factor = (
        (1 - target_prevalence)
        / (1 - source_prevalence)
    )

    numerator = probabilities * default_factor

    denominator = (
        numerator
        + (1 - probabilities) * non_default_factor
    )

    adjusted = numerator / denominator

    return np.clip(adjusted, 0, 1)


# ============================================================
# WEIGHTED PERFORMANCE METRICS
# ============================================================

def calculate_weighted_metrics(
    labels,
    probabilities,
    weights,
    threshold,
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tp = float(
        weights[(labels == 1) & (predictions == 1)].sum()
    )

    fp = float(
        weights[(labels == 0) & (predictions == 1)].sum()
    )

    tn = float(
        weights[(labels == 0) & (predictions == 0)].sum()
    )

    fn = float(
        weights[(labels == 1) & (predictions == 0)].sum()
    )

    total = tp + fp + tn + fn

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0

    f1_denominator = precision + recall

    f1 = (
        2 * precision * recall / f1_denominator
        if f1_denominator > 0
        else 0.0
    )

    accuracy = (tp + tn) / total

    predicted_positive_rate = (tp + fp) / total

    clipped_probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    brier_score = float(
        np.average(
            (probabilities - labels) ** 2,
            weights=weights,
        )
    )

    log_loss = float(
        np.average(
            -(
                labels * np.log(clipped_probabilities)
                + (1 - labels)
                * np.log(1 - clipped_probabilities)
            ),
            weights=weights,
        )
    )

    return {
        "Weighted_TP": tp,
        "Weighted_FP": fp,
        "Weighted_TN": tn,
        "Weighted_FN": fn,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": f1,
        "Accuracy": accuracy,
        "Predicted_Positive_Rate": predicted_positive_rate,
        "Brier_Score": brier_score,
        "Log_Loss": log_loss,
    }


# ============================================================
# PREVALENCE SCENARIOS
# ============================================================

def build_scenarios(source_prevalence):

    scenarios = TARGET_PREVALENCE_SCENARIOS + [
        source_prevalence
    ]

    scenarios = sorted(set(scenarios))

    require(
        all(0 < value < 1 for value in scenarios),
        "All target prevalence scenarios must be between 0 and 1.",
    )

    return scenarios


# ============================================================
# MAIN ANALYSIS
# ============================================================

def run_analysis(data, source_prevalence):

    labels = data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    scenarios = build_scenarios(source_prevalence)

    records = []

    print("\n========== PREVALENCE-SHIFT STRESS TESTING ==========")

    print("Validation applicants:", len(data))
    print("Validation defaults:", int(labels.sum()))
    print("Source prevalence:", f"{source_prevalence:.6f}")
    print("Fixed threshold:", FIXED_THRESHOLD)
    print("Number of scenarios:", len(scenarios))

    for target_prevalence in scenarios:

        weights = calculate_importance_weights(
            labels,
            source_prevalence,
            target_prevalence,
        )

        adjusted_probabilities = adjust_probabilities(
            probabilities,
            source_prevalence,
            target_prevalence,
        )

        # Approach 1:
        # Importance-weighted evaluation using original probabilities.
        original_metrics = calculate_weighted_metrics(
            labels,
            probabilities,
            weights,
            FIXED_THRESHOLD,
        )

        # Approach 2:
        # Prior-adjusted probabilities evaluated using the same
        # importance weights and the same numeric threshold.
        adjusted_metrics = calculate_weighted_metrics(
            labels,
            adjusted_probabilities,
            weights,
            FIXED_THRESHOLD,
        )

        record = {
            "Target_Default_Prevalence": target_prevalence,
            "Source_Default_Prevalence": source_prevalence,
            "Prevalence_Change": (
                target_prevalence - source_prevalence
            ),
            "Fixed_Threshold": FIXED_THRESHOLD,
            "Is_Baseline_Scenario": bool(
                np.isclose(
                    target_prevalence,
                    source_prevalence,
                )
            ),
            "Importance_Weight_Default": (
                target_prevalence / source_prevalence
            ),
            "Importance_Weight_Non_Default": (
                (1 - target_prevalence)
                / (1 - source_prevalence)
            ),
            "Adjusted_Probability_Mean": float(
                np.mean(adjusted_probabilities)
            ),
            "Adjusted_Probability_Median": float(
                np.median(adjusted_probabilities)
            ),
            "Adjusted_Probability_Std": float(
                np.std(adjusted_probabilities, ddof=1)
            ),
            "Adjusted_Probability_Weighted_Mean": float(
                np.average(
                    adjusted_probabilities,
                    weights=weights,
                )
            ),
        }

        for metric, value in original_metrics.items():
            record[f"Original_{metric}"] = value

        for metric, value in adjusted_metrics.items():
            record[f"Prior_Adjusted_{metric}"] = value

        records.append(record)

        print(
            f"Prevalence={target_prevalence:.4f} | "
            f"Original precision="
            f"{original_metrics['Precision']:.4f} | "
            f"Adjusted precision="
            f"{adjusted_metrics['Precision']:.4f} | "
            f"Original review rate="
            f"{original_metrics['Predicted_Positive_Rate']:.4f}"
        )

    results = pd.DataFrame(records)

    require(
        results["Target_Default_Prevalence"].is_unique,
        "Duplicate prevalence scenarios detected.",
    )

    numeric_columns = results.select_dtypes(
        include=[np.number]
    ).columns

    require(
        np.isfinite(
            results[numeric_columns].to_numpy(dtype=float)
        ).all(),
        "Non-finite numerical results detected.",
    )

    require(
        np.allclose(
            results["Original_Recall"],
            results["Original_Recall"].iloc[0],
            atol=1e-10,
        ),
        "Original recall changed unexpectedly under pure prior reweighting.",
    )

    require(
        np.allclose(
            results["Original_Specificity"],
            results["Original_Specificity"].iloc[0],
            atol=1e-10,
        ),
        "Original specificity changed unexpectedly under pure prior reweighting.",
    )

    add_audit(
        "Prevalence scenario coverage",
        "PASS",
        f"Evaluated {len(results)} unique prevalence scenarios.",
    )

    add_audit(
        "Importance-weight validation",
        "PASS",
        "Weights were calculated from source and target prevalence.",
    )

    add_audit(
        "Prior-probability adjustment",
        "PASS",
        "Applied Bayes prior correction under the label-shift assumption.",
    )

    add_audit(
        "Class-conditional metric invariance",
        "PASS",
        "Original-score recall and specificity remained unchanged.",
    )

    add_audit(
        "Threshold consistency",
        "PASS",
        f"All scenarios used threshold {FIXED_THRESHOLD}.",
    )

    add_audit(
        "Calibration interpretation",
        "PASS",
        "Prior adjustment is a hypothetical label-shift correction, not proof of calibration.",
    )

    return results


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_visualizations(results):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    prevalence = (
        results["Target_Default_Prevalence"] * 100
    )

    # --------------------------------------------------------
    # Figure 1: Precision under prevalence shift
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        prevalence,
        results["Original_Precision"],
        marker="o",
        label="Original probabilities",
    )

    plt.plot(
        prevalence,
        results["Prior_Adjusted_Precision"],
        marker="s",
        label="Prior-adjusted probabilities",
    )

    plt.xlabel("Target Default Prevalence (%)")
    plt.ylabel("Weighted Precision")
    plt.title("Precision Under Hypothetical Prevalence Shift")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    precision_path = (
        FIGURE_DIR
        / "neural_network_prevalence_shift_precision.png"
    )

    plt.savefig(
        precision_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 2: Expected review workload
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        prevalence,
        results["Original_Predicted_Positive_Rate"] * 100,
        marker="o",
        label="Original probabilities",
    )

    plt.plot(
        prevalence,
        results["Prior_Adjusted_Predicted_Positive_Rate"] * 100,
        marker="s",
        label="Prior-adjusted probabilities",
    )

    plt.xlabel("Target Default Prevalence (%)")
    plt.ylabel("Weighted Predicted Positive Rate (%)")
    plt.title("Expected Review Workload Under Prevalence Shift")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    workload_path = (
        FIGURE_DIR
        / "neural_network_prevalence_shift_workload.png"
    )

    plt.savefig(
        workload_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 3: Prior-adjusted mean probability
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        prevalence,
        results["Adjusted_Probability_Mean"],
        marker="o",
        label="Unweighted adjusted probability mean",
    )

    plt.plot(
        prevalence,
        results["Adjusted_Probability_Weighted_Mean"],
        marker="s",
        label="Importance-weighted adjusted probability mean",
    )

    plt.plot(
        prevalence,
        results["Target_Default_Prevalence"],
        linestyle="--",
        label="Target prevalence",
    )

    plt.xlabel("Target Default Prevalence")
    plt.ylabel("Mean Predicted Probability")
    plt.title("Prior-Adjusted Probability Summary")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    probability_path = (
        FIGURE_DIR
        / "neural_network_prevalence_shift_probability.png"
    )

    plt.savefig(
        probability_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    add_audit(
        "Visualization generation",
        "PASS",
        (
            f"Generated {precision_path.name}, "
            f"{workload_path.name} and {probability_path.name}."
        ),
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.10f",
    )

    audit = pd.DataFrame(AUDIT_RECORDS)

    audit.to_csv(
        AUDIT_PATH,
        index=False,
    )

    require(
        OUTPUT_PATH.exists() and AUDIT_PATH.exists(),
        "Output files were not created successfully.",
    )

    print("\n========== OUTPUT SUMMARY ==========")

    print("Main report:", OUTPUT_PATH)
    print("Audit report:", AUDIT_PATH)

    print("\nPrevalence scenarios:")
    print(
        results[
            [
                "Target_Default_Prevalence",
                "Original_Precision",
                "Prior_Adjusted_Precision",
                "Original_Recall",
                "Original_Predicted_Positive_Rate",
                "Prior_Adjusted_Predicted_Positive_Rate",
            ]
        ].to_string(index=False)
    )

    print("\nAudit checks:", len(audit))
    print("Audit status counts:")
    print(audit["Status"].value_counts().to_dict())

    require(
        (audit["Status"] == "PASS").all(),
        "One or more audit checks did not pass.",
    )

    print("\nAll audit checks passed.")


# ============================================================
# MAIN
# ============================================================

def main():

    data, source_prevalence = load_predictions()

    results = run_analysis(
        data,
        source_prevalence,
    )

    create_visualizations(results)

    save_outputs(results)

    print("\nIndependent test set accessed: NO")
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()
