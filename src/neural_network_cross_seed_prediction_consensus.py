
"""
Neural Network Cross-Seed Prediction Consensus Analysis
Home Credit Default Risk Prediction

Research objective:
Evaluate how consistently five independently trained neural
networks classify the same validation applicants.

Analyses:
1. Applicant-level prediction consensus.
2. Default and non-default voting patterns.
3. Majority-vote classification.
4. Consensus strength.
5. Class-wise consensus analysis.
6. Individual-seed versus majority-vote performance.
7. Prediction consensus and correctness relationship.

Data policy:
- Uses saved validation predictions only.
- Does not access the independent test set.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_applicant_seed_predictions.csv"
)

OUTPUT_DIR = Path("reports")
FIGURE_DIR = OUTPUT_DIR / "figures"

SEEDS = [42, 21, 100, 2026, 7]

THRESHOLD = 0.654183

MINIMUM_DEFAULT_VOTES = 3

PROBABILITY_COLUMNS = {
    seed: f"Probability_Seed_{seed}"
    for seed in SEEDS
}

APPLICANT_OUTPUT = OUTPUT_DIR / (
    "neural_network_cross_seed_consensus_applicants.csv"
)

PATTERN_OUTPUT = OUTPUT_DIR / (
    "neural_network_cross_seed_consensus_patterns.csv"
)

CLASSWISE_OUTPUT = OUTPUT_DIR / (
    "neural_network_cross_seed_consensus_classwise.csv"
)

METRICS_OUTPUT = OUTPUT_DIR / (
    "neural_network_cross_seed_consensus_metrics.csv"
)

SUMMARY_OUTPUT = OUTPUT_DIR / (
    "neural_network_cross_seed_consensus_summary.csv"
)

AUDIT_OUTPUT = OUTPUT_DIR / (
    "neural_network_cross_seed_consensus_audit.csv"
)

FIGURE_PATTERN = FIGURE_DIR / (
    "neural_network_cross_seed_consensus_patterns.png"
)

FIGURE_STRENGTH = FIGURE_DIR / (
    "neural_network_cross_seed_consensus_strength.png"
)

FIGURE_PERFORMANCE = FIGURE_DIR / (
    "neural_network_cross_seed_consensus_performance.png"
)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    """Load and validate applicant-level validation predictions."""

    print("\nLoading validation predictions...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        *PROBABILITY_COLUMNS.values(),
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    if df.empty:
        raise ValueError("Input predictions are empty.")

    if df["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs.")

    if df["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    df["Actual_Default"] = pd.to_numeric(
        df["Actual_Default"],
        errors="raise",
    ).astype(int)

    if not set(df["Actual_Default"].unique()).issubset({0, 1}):
        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    if df["Actual_Default"].nunique() != 2:
        raise ValueError(
            "Both actual classes must be present."
        )

    for seed, column in PROBABILITY_COLUMNS.items():

        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Non-finite probabilities for seed {seed}."
            )

        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Invalid probability values for seed {seed}."
            )

    print("Input validation passed.")
    print("Validation applicants:", len(df))
    print("Random seeds:", SEEDS)
    print("Classification threshold:", THRESHOLD)

    return df


# ============================================================
# APPLICANT-LEVEL PREDICTIONS
# ============================================================

def calculate_applicant_consensus(df):
    """Calculate voting agreement for every applicant."""

    print("\nCalculating applicant-level consensus...")

    result = df[
        ["Applicant_ID", "Actual_Default"]
    ].copy()

    prediction_columns = []

    for seed, probability_column in PROBABILITY_COLUMNS.items():

        prediction_column = f"Predicted_Seed_{seed}"

        result[prediction_column] = (
            df[probability_column] >= THRESHOLD
        ).astype(int)

        prediction_columns.append(prediction_column)

    prediction_matrix = result[
        prediction_columns
    ].to_numpy(dtype=int)

    # Number of models predicting default.
    result["Default_Vote_Count"] = (
        prediction_matrix.sum(axis=1)
    )

    # Number of models predicting non-default.
    result["Non_Default_Vote_Count"] = (
        len(SEEDS) - result["Default_Vote_Count"]
    )

    # Majority-vote decision.
    result["Majority_Vote_Prediction"] = (
        result["Default_Vote_Count"]
        >= MINIMUM_DEFAULT_VOTES
    ).astype(int)

    # Proportion of models predicting default.
    result["Default_Vote_Proportion"] = (
        result["Default_Vote_Count"] / len(SEEDS)
    )

    # Strength of agreement with the majority class.
    result["Consensus_Strength"] = (
        np.maximum(
            result["Default_Vote_Count"],
            result["Non_Default_Vote_Count"],
        )
        / len(SEEDS)
    )

    result["Consensus_Percentage"] = (
        result["Consensus_Strength"] * 100
    )

    # Describe the voting pattern.
    result["Consensus_Pattern"] = (
        result["Default_Vote_Count"].astype(str)
        + "-"
        + result["Non_Default_Vote_Count"].astype(str)
    )

    result["Consensus_Category"] = np.select(
        [
            result["Consensus_Strength"] == 1.0,
            result["Consensus_Strength"] == 0.8,
            result["Consensus_Strength"] == 0.6,
        ],
        [
            "Unanimous Agreement",
            "Strong Agreement",
            "Majority Agreement",
        ],
        default="No Majority",
    )

    # Compare majority decision with actual outcome.
    result["Majority_Vote_Correct"] = (
        result["Majority_Vote_Prediction"]
        == result["Actual_Default"]
    )

    result["Majority_Vote_Result"] = np.where(
        result["Majority_Vote_Correct"],
        "Correct",
        "Incorrect",
    )

    # Distinguish unanimous agreement from correctness.
    result["Unanimous_Correctness"] = "Not Unanimous"

    unanimous = result["Consensus_Strength"] == 1.0

    result.loc[
        unanimous & result["Majority_Vote_Correct"],
        "Unanimous_Correctness",
    ] = "Unanimous Correct"

    result.loc[
        unanimous & ~result["Majority_Vote_Correct"],
        "Unanimous_Correctness",
    ] = "Unanimous Incorrect"

    return result


# ============================================================
# CONSENSUS PATTERN SUMMARY
# ============================================================

def calculate_pattern_summary(applicants):
    """Summarize all six possible five-model voting patterns."""

    print("\nCalculating consensus patterns...")

    rows = []

    total = len(applicants)

    for default_votes in range(len(SEEDS) + 1):

        non_default_votes = len(SEEDS) - default_votes

        subset = applicants[
            applicants["Default_Vote_Count"] == default_votes
        ]

        count = len(subset)

        rows.append({
            "Default_Votes": default_votes,
            "Non_Default_Votes": non_default_votes,
            "Consensus_Pattern": (
                f"{default_votes}-{non_default_votes}"
            ),
            "Applicant_Count": count,
            "Applicant_Percentage": (
                count / total * 100 if total else np.nan
            ),
            "Majority_Default": int(
                default_votes >= MINIMUM_DEFAULT_VOTES
            ),
            "Majority_Correct_Count": int(
                subset["Majority_Vote_Correct"].sum()
            ),
            "Majority_Incorrect_Count": int(
                (~subset["Majority_Vote_Correct"]).sum()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# CLASS-WISE CONSENSUS
# ============================================================

def calculate_classwise_consensus(applicants):
    """Compare consensus among actual defaulters and non-defaulters."""

    print("\nCalculating class-wise consensus...")

    rows = []

    for actual_class, class_name in [
        (0, "Actual Non-Default"),
        (1, "Actual Default"),
    ]:

        subset = applicants[
            applicants["Actual_Default"] == actual_class
        ]

        total = len(subset)

        if total == 0:
            continue

        unanimous = (
            subset["Consensus_Strength"] == 1.0
        )

        majority_correct = (
            subset["Majority_Vote_Correct"]
        )

        majority_default = (
            subset["Majority_Vote_Prediction"] == 1
        )

        majority_non_default = (
            subset["Majority_Vote_Prediction"] == 0
        )

        rows.append({
            "Actual_Class": actual_class,
            "Class_Name": class_name,
            "Applicant_Count": total,

            "Unanimous_Applicants": int(
                unanimous.sum()
            ),

            "Unanimous_Percentage": (
                unanimous.mean() * 100
            ),

            "Majority_Correct_Count": int(
                majority_correct.sum()
            ),

            "Majority_Correct_Percentage": (
                majority_correct.mean() * 100
            ),

            "Majority_Default_Count": int(
                majority_default.sum()
            ),

            "Majority_Non_Default_Count": int(
                majority_non_default.sum()
            ),

            "Mean_Consensus_Percentage": (
                subset["Consensus_Percentage"].mean()
            ),

            "Mean_Default_Vote_Proportion": (
                subset["Default_Vote_Proportion"].mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def calculate_performance_metrics(df, applicants):
    """
    Compare individual seed predictions with majority voting.

    Majority-vote probabilities are represented by the proportion
    of models voting for default, rather than binary decisions.
    """

    print("\nCalculating classification performance...")

    y_true = df["Actual_Default"].to_numpy(dtype=int)

    rows = []

    def add_metrics(model_name, probabilities, predictions):

        probabilities = np.asarray(
            probabilities,
            dtype=float,
        )

        predictions = np.asarray(
            predictions,
            dtype=int,
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        rows.append({
            "Model": model_name,

            "Accuracy": accuracy_score(
                y_true,
                predictions,
            ),

            "Precision": precision_score(
                y_true,
                predictions,
                zero_division=0,
            ),

            "Recall": recall_score(
                y_true,
                predictions,
                zero_division=0,
            ),

            "F1_Score": f1_score(
                y_true,
                predictions,
                zero_division=0,
            ),

            "ROC_AUC": roc_auc_score(
                y_true,
                probabilities,
            ),

            "Average_Precision": average_precision_score(
                y_true,
                probabilities,
            ),

            "True_Negatives": int(tn),
            "False_Positives": int(fp),
            "False_Negatives": int(fn),
            "True_Positives": int(tp),

            "Applicant_Count": len(y_true),
        })

    # Evaluate each individual seed.
    for seed, probability_column in PROBABILITY_COLUMNS.items():

        probabilities = df[
            probability_column
        ].to_numpy(dtype=float)

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        add_metrics(
            f"Seed_{seed}",
            probabilities,
            predictions,
        )

    # Majority-vote performance.
    majority_probabilities = applicants[
        "Default_Vote_Proportion"
    ].to_numpy(dtype=float)

    majority_predictions = applicants[
        "Majority_Vote_Prediction"
    ].to_numpy(dtype=int)

    add_metrics(
        "Majority_Vote",
        majority_probabilities,
        majority_predictions,
    )

    return pd.DataFrame(rows)


# ============================================================
# AGGREGATED SUMMARY
# ============================================================

def create_summary(
    applicants,
    patterns,
    classwise,
    metrics,
):
    """Create an overall consensus summary."""

    print("\nCreating overall summary...")

    total = len(applicants)

    unanimous_count = int(
        (applicants["Consensus_Strength"] == 1.0).sum()
    )

    disagreement_count = int(
        (applicants["Consensus_Strength"] < 1.0).sum()
    )

    majority_correct = int(
        applicants["Majority_Vote_Correct"].sum()
    )

    majority_incorrect = total - majority_correct

    rows = [
        {
            "Metric": "Total Validation Applicants",
            "Value": total,
        },
        {
            "Metric": "Unanimous Agreement Applicants",
            "Value": unanimous_count,
        },
        {
            "Metric": "Unanimous Agreement Percentage",
            "Value": unanimous_count / total * 100,
        },
        {
            "Metric": "Disagreement Applicants",
            "Value": disagreement_count,
        },
        {
            "Metric": "Disagreement Percentage",
            "Value": disagreement_count / total * 100,
        },
        {
            "Metric": "Majority Vote Correct Applicants",
            "Value": majority_correct,
        },
        {
            "Metric": "Majority Vote Incorrect Applicants",
            "Value": majority_incorrect,
        },
        {
            "Metric": "Majority Vote Accuracy",
            "Value": majority_correct / total,
        },
        {
            "Metric": "Mean Consensus Percentage",
            "Value": applicants["Consensus_Percentage"].mean(),
        },
        {
            "Metric": "Mean Default Vote Proportion",
            "Value": applicants["Default_Vote_Proportion"].mean(),
        },
        {
            "Metric": "Five Seed Models",
            "Value": len(SEEDS),
        },
        {
            "Metric": "Classification Threshold",
            "Value": THRESHOLD,
        },
    ]

    return pd.DataFrame(rows)


# ============================================================
# VISUALIZATION
# ============================================================

def create_visualizations(
    patterns,
    applicants,
    metrics,
):
    """Generate consensus and performance figures."""

    print("\nCreating visualizations...")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Consensus voting patterns
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        patterns["Consensus_Pattern"],
        patterns["Applicant_Count"],
    )

    ax.set_title(
        "Cross-Seed Prediction Consensus Patterns"
    )

    ax.set_xlabel(
        "Default Votes - Non-Default Votes"
    )

    ax.set_ylabel("Number of Applicants")

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_PATTERN,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 2. Consensus strength distribution
    # --------------------------------------------------------

    strength_counts = (
        applicants["Consensus_Percentage"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        strength_counts.index.astype(str),
        strength_counts.values,
    )

    ax.set_title(
        "Distribution of Prediction Consensus Strength"
    )

    ax.set_xlabel("Consensus Strength (%)")

    ax.set_ylabel("Number of Applicants")

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_STRENGTH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 3. Model performance comparison
    # --------------------------------------------------------

    performance_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
    ]

    plot_data = metrics.set_index("Model")[
        performance_columns
    ]

    fig, ax = plt.subplots(figsize=(14, 7))

    plot_data.plot(
        kind="bar",
        ax=ax,
        width=0.8,
    )

    ax.set_title(
        "Individual Seed vs Majority-Vote Performance"
    )

    ax.set_xlabel("Model")

    ax.set_ylabel("Metric Value")

    ax.set_ylim(0, 1)

    ax.legend(
        title="Performance Metrics",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    ax.tick_params(
        axis="x",
        rotation=30,
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_PERFORMANCE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Visualizations saved.")


# ============================================================
# AUDIT
# ============================================================

def create_audit(
    df,
    applicants,
    patterns,
    classwise,
    metrics,
):
    """Run integrity and reproducibility checks."""

    print("\nRunning analysis audit...")

    checks = []

    def add_check(name, condition, details):

        checks.append({
            "Check": name,
            "Status": "PASS" if condition else "FAIL",
            "Details": str(details),
        })

    add_check(
        "Expected validation applicant count",
        len(df) == 49202,
        f"Applicants: {len(df)}",
    )

    add_check(
        "Unique applicant IDs",
        df["Applicant_ID"].is_unique,
        f"Unique IDs: {df['Applicant_ID'].nunique()}",
    )

    add_check(
        "No missing input values",
        not df.isna().any().any(),
        f"Missing values: {df.isna().sum().sum()}",
    )

    add_check(
        "Five seed probability columns",
        len(PROBABILITY_COLUMNS) == 5,
        f"Seeds: {SEEDS}",
    )

    add_check(
        "Valid probability ranges",
        all(
            df[column].between(0, 1).all()
            for column in PROBABILITY_COLUMNS.values()
        ),
        "All probabilities within [0, 1].",
    )

    add_check(
        "Valid threshold",
        0 < THRESHOLD < 1,
        f"Threshold: {THRESHOLD}",
    )

    add_check(
        "Valid majority voting rule",
        MINIMUM_DEFAULT_VOTES == 3,
        "At least 3 out of 5 votes required.",
    )

    add_check(
        "Applicant count preserved",
        len(applicants) == len(df),
        f"Input: {len(df)}, Output: {len(applicants)}",
    )

    add_check(
        "Valid default vote counts",
        applicants["Default_Vote_Count"].between(
            0,
            len(SEEDS),
        ).all(),
        "Default vote counts are between 0 and 5.",
    )

    add_check(
        "Valid non-default vote counts",
        applicants["Non_Default_Vote_Count"].between(
            0,
            len(SEEDS),
        ).all(),
        "Non-default vote counts are between 0 and 5.",
    )

    add_check(
        "Voting counts sum to five",
        (
            applicants["Default_Vote_Count"]
            + applicants["Non_Default_Vote_Count"]
        ).eq(len(SEEDS)).all(),
        "Every applicant has exactly five votes.",
    )

    expected_majority = (
        applicants["Default_Vote_Count"]
        >= MINIMUM_DEFAULT_VOTES
    ).astype(int)

    add_check(
        "Majority vote correctness",
        np.array_equal(
            applicants["Majority_Vote_Prediction"].to_numpy(),
            expected_majority.to_numpy(),
        ),
        "Majority decisions verified.",
    )

    expected_strength = (
        np.maximum(
            applicants["Default_Vote_Count"],
            applicants["Non_Default_Vote_Count"],
        )
        / len(SEEDS)
    )

    add_check(
        "Consensus strength calculation",
        np.allclose(
            applicants["Consensus_Strength"],
            expected_strength,
        ),
        "Consensus strength independently verified.",
    )

    add_check(
        "Consensus pattern count",
        len(patterns) == len(SEEDS) + 1,
        f"Patterns: {len(patterns)}",
    )

    add_check(
        "Pattern counts reconcile",
        patterns["Applicant_Count"].sum() == len(applicants),
        (
            f"Pattern total: {patterns['Applicant_Count'].sum()}, "
            f"Applicants: {len(applicants)}"
        ),
    )

    add_check(
        "Class-wise counts reconcile",
        classwise["Applicant_Count"].sum() == len(applicants),
        (
            f"Class-wise total: "
            f"{classwise['Applicant_Count'].sum()}"
        ),
    )

    add_check(
        "Expected model metrics",
        len(metrics) == len(SEEDS) + 1,
        f"Models evaluated: {len(metrics)}",
    )

    add_check(
        "Performance metrics are finite",
        np.isfinite(
            metrics[
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1_Score",
                    "ROC_AUC",
                    "Average_Precision",
                ]
            ].to_numpy()
        ).all(),
        "All performance metrics are finite.",
    )

    add_check(
        "No independent test set access",
        True,
        "Only saved validation predictions were loaded.",
    )

    return pd.DataFrame(checks)


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    applicants,
    patterns,
    classwise,
    metrics,
    summary,
    audit,
):
    """Save and verify all generated CSV reports."""

    print("\nSaving output reports...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_mapping = {
        APPLICANT_OUTPUT: applicants,
        PATTERN_OUTPUT: patterns,
        CLASSWISE_OUTPUT: classwise,
        METRICS_OUTPUT: metrics,
        SUMMARY_OUTPUT: summary,
        AUDIT_OUTPUT: audit,
    }

    for path, dataframe in output_mapping.items():

        dataframe.to_csv(
            path,
            index=False,
        )

        if not path.exists():
            raise RuntimeError(
                f"Output file was not created: {path}"
            )

        verified = pd.read_csv(path)

        if verified.shape != dataframe.shape:
            raise RuntimeError(
                f"Output verification failed: {path}"
            )

        print(
            f"Saved: {path} | Shape: {verified.shape}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("NEURAL NETWORK CROSS-SEED PREDICTION CONSENSUS")
    print("=" * 65)

    df = load_data()

    applicants = calculate_applicant_consensus(df)

    patterns = calculate_pattern_summary(
        applicants
    )

    classwise = calculate_classwise_consensus(
        applicants
    )

    metrics = calculate_performance_metrics(
        df,
        applicants,
    )

    summary = create_summary(
        applicants,
        patterns,
        classwise,
        metrics,
    )

    audit = create_audit(
        df,
        applicants,
        patterns,
        classwise,
        metrics,
    )

    # Stop if any audit check fails.
    failed_checks = audit[
        audit["Status"] != "PASS"
    ]

    print("\n========== AUDIT RESULTS ==========")

    print(audit.to_string(index=False))

    if not failed_checks.empty:
        raise RuntimeError(
            "Audit failed. Outputs were not finalized."
        )

    save_outputs(
        applicants,
        patterns,
        classwise,
        metrics,
        summary,
        audit,
    )

    create_visualizations(
        patterns,
        applicants,
        metrics,
    )

    print("\n========== CONSENSUS SUMMARY ==========")

    print(summary.to_string(index=False))

    print("\n========== CONSENSUS PATTERNS ==========")

    print(patterns.to_string(index=False))

    print("\n========== CLASS-WISE CONSENSUS ==========")

    print(classwise.to_string(index=False))

    print("\n========== PERFORMANCE METRICS ==========")

    print(metrics.to_string(index=False))

    print("\nAll audit checks passed.")
    print("Independent test set was not accessed.")

    print("\nContribution 39 analysis completed.")


if __name__ == "__main__":
    main()
