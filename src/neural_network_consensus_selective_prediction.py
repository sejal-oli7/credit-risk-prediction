
"""
Neural Network Consensus-Based Selective Prediction Analysis
Home Credit Default Risk Prediction

Research objective:
Evaluate whether rejecting low-consensus predictions improves
classification reliability among accepted validation applicants.

Analyses:
1. Coverage and abstention analysis.
2. Selective accuracy and selective risk.
3. Risk-coverage relationship.
4. Class-wise coverage.
5. Threshold sensitivity.
6. Comparison against full-coverage majority voting.
7. Comprehensive data and output audit.

Data policy:
- Uses saved validation consensus predictions only.
- Does not access the independent test set.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_cross_seed_consensus_applicants.csv"
)

OUTPUT_DIR = Path("reports")
FIGURE_DIR = OUTPUT_DIR / "figures"

EXPECTED_APPLICANTS = 49202

CONSENSUS_THRESHOLDS = [0.60, 0.80, 1.00]

MINIMUM_DEFAULT_VOTES = 3

SEED_COUNT = 5

APPLICANT_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_applicants.csv"
)

COVERAGE_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_coverage.csv"
)

CLASSWISE_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_classwise.csv"
)

RISK_COVERAGE_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_risk_coverage.csv"
)

SUMMARY_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_summary.csv"
)

AUDIT_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_audit.csv"
)

FIGURE_COVERAGE = FIGURE_DIR / (
    "neural_network_selective_prediction_coverage.png"
)

FIGURE_RISK_COVERAGE = FIGURE_DIR / (
    "neural_network_selective_prediction_risk_coverage.png"
)

FIGURE_CLASSWISE = FIGURE_DIR / (
    "neural_network_selective_prediction_classwise.png"
)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    """Load and validate saved validation consensus predictions."""

    print("\nLoading validation consensus predictions...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Majority_Vote_Prediction",
        "Consensus_Strength",
        "Default_Vote_Count",
        "Non_Default_Vote_Count",
        "Majority_Vote_Correct",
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
        raise ValueError("Input dataset is empty.")

    if len(df) != EXPECTED_APPLICANTS:
        raise ValueError(
            f"Expected {EXPECTED_APPLICANTS} applicants, "
            f"received {len(df)}."
        )

    if df["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs.")

    if df["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    integer_columns = [
        "Actual_Default",
        "Majority_Vote_Prediction",
        "Default_Vote_Count",
        "Non_Default_Vote_Count",
    ]

    for column in integer_columns:

        numeric = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if not np.isfinite(numeric).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

        if not numeric.eq(numeric.astype(int)).all():
            raise ValueError(
                f"Non-integer values in {column}."
            )

        df[column] = numeric.astype(int)

    df["Consensus_Strength"] = pd.to_numeric(
        df["Consensus_Strength"],
        errors="raise",
    )

    if not np.isfinite(
        df["Consensus_Strength"]
    ).all():
        raise ValueError(
            "Non-finite consensus strength."
        )

    if not df["Actual_Default"].isin([0, 1]).all():
        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    if df["Actual_Default"].nunique() != 2:
        raise ValueError(
            "Both actual classes must be present."
        )

    if not df["Majority_Vote_Prediction"].isin([0, 1]).all():
        raise ValueError(
            "Majority predictions must be binary."
        )

    if not df["Default_Vote_Count"].between(
        0, SEED_COUNT
    ).all():
        raise ValueError(
            "Invalid default vote counts."
        )

    if not df["Non_Default_Vote_Count"].between(
        0, SEED_COUNT
    ).all():
        raise ValueError(
            "Invalid non-default vote counts."
        )

    if not np.allclose(
        df["Default_Vote_Count"]
        + df["Non_Default_Vote_Count"],
        SEED_COUNT,
    ):
        raise ValueError(
            "Voting counts do not sum to five."
        )

    if not df["Consensus_Strength"].between(
        0, 1
    ).all():
        raise ValueError(
            "Consensus strength must be within [0, 1]."
        )

    expected_strength = (
        np.maximum(
            df["Default_Vote_Count"],
            df["Non_Default_Vote_Count"],
        )
        / SEED_COUNT
    )

    if not np.allclose(
        df["Consensus_Strength"],
        expected_strength,
    ):
        raise ValueError(
            "Consensus strength calculation mismatch."
        )

    expected_prediction = (
        df["Default_Vote_Count"]
        >= MINIMUM_DEFAULT_VOTES
    ).astype(int)

    if not np.array_equal(
        df["Majority_Vote_Prediction"],
        expected_prediction,
    ):
        raise ValueError(
            "Majority-vote predictions are inconsistent."
        )

    expected_correctness = (
        df["Majority_Vote_Prediction"]
        == df["Actual_Default"]
    )

    stored_correctness = (
        df["Majority_Vote_Correct"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    if stored_correctness.isna().any():
        raise ValueError(
            "Invalid majority correctness values."
        )

    if not np.array_equal(
        stored_correctness.to_numpy(),
        expected_correctness.to_numpy(),
    ):
        raise ValueError(
            "Majority correctness values do not match."
        )

    df["Majority_Vote_Correct"] = expected_correctness

    print("Input validation passed.")
    print("Validation applicants:", len(df))
    print("Consensus thresholds:", CONSENSUS_THRESHOLDS)

    return df


# ============================================================
# APPLICANT-LEVEL SELECTIVE PREDICTIONS
# ============================================================

def calculate_applicant_predictions(df):
    """
    Calculate acceptance and abstention decisions.

    A prediction is accepted when consensus strength is
    greater than or equal to the selected threshold.
    """

    print("\nCalculating applicant-level selective predictions...")

    result = df.copy()

    for threshold in CONSENSUS_THRESHOLDS:

        label = int(threshold * 100)

        accepted_column = f"Accepted_{label}"

        result[accepted_column] = (
            result["Consensus_Strength"] >= threshold
        )

        prediction_column = f"Selective_Prediction_{label}"

        result[prediction_column] = (
            result["Majority_Vote_Prediction"]
            .where(result[accepted_column], np.nan)
        )

        result[f"Decision_{label}"] = np.where(
            result[accepted_column],
            "Accepted",
            "Abstained",
        )

        result[f"Correct_{label}"] = (
            result[accepted_column]
            & result["Majority_Vote_Correct"]
        )

        result[f"Error_{label}"] = (
            result[accepted_column]
            & ~result["Majority_Vote_Correct"]
        )

    print("Applicant-level decisions calculated.")

    return result


# ============================================================
# COVERAGE AND SELECTIVE PERFORMANCE
# ============================================================

def calculate_coverage_summary(applicants):
    """Calculate coverage and selective performance by threshold."""

    print("\nCalculating coverage and selective performance...")

    rows = []

    total = len(applicants)

    for threshold in CONSENSUS_THRESHOLDS:

        label = int(threshold * 100)

        accepted = applicants[
            applicants[f"Accepted_{label}"]
        ]

        accepted_count = len(accepted)

        abstained_count = total - accepted_count

        coverage = accepted_count / total

        abstention_rate = abstained_count / total

        if accepted_count == 0:
            raise ValueError(
                f"No accepted applicants at {threshold:.0%}."
            )

        y_true = accepted["Actual_Default"]

        y_pred = accepted["Majority_Vote_Prediction"]

        accuracy = accuracy_score(
            y_true,
            y_pred,
        )

        error_rate = 1 - accuracy

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            y_pred,
        )

        rows.append({
            "Minimum_Consensus": threshold,
            "Accepted_Applicants": accepted_count,
            "Abstained_Applicants": abstained_count,
            "Total_Applicants": total,
            "Coverage": coverage,
            "Coverage_Percentage": coverage * 100,
            "Abstention_Rate": abstention_rate,
            "Abstention_Percentage": abstention_rate * 100,
            "Selective_Accuracy": accuracy,
            "Selective_Risk": error_rate,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "Balanced_Accuracy": balanced_accuracy,
            "Accepted_Correct": int(
                accepted["Majority_Vote_Correct"].sum()
            ),
            "Accepted_Errors": int(
                (~accepted["Majority_Vote_Correct"]).sum()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# CLASS-WISE COVERAGE
# ============================================================

def calculate_classwise_coverage(applicants):
    """
    Evaluate acceptance and abstention separately for
    actual non-default and default applicants.
    """

    print("\nCalculating class-wise coverage...")

    rows = []

    for threshold in CONSENSUS_THRESHOLDS:

        label = int(threshold * 100)

        accepted_mask = applicants[
            f"Accepted_{label}"
        ]

        for actual_class, class_name in [
            (0, "Actual Non-Default"),
            (1, "Actual Default"),
        ]:

            class_data = applicants[
                applicants["Actual_Default"] == actual_class
            ]

            accepted = class_data[
                f"Accepted_{label}"
            ]

            accepted_data = class_data[accepted]

            total_count = len(class_data)

            accepted_count = int(accepted.sum())

            abstained_count = total_count - accepted_count

            correct_count = int(
                accepted_data["Majority_Vote_Correct"].sum()
            )

            error_count = (
                accepted_count - correct_count
            )

            rows.append({
                "Minimum_Consensus": threshold,
                "Actual_Class": actual_class,
                "Class_Name": class_name,
                "Total_Applicants": total_count,
                "Accepted_Applicants": accepted_count,
                "Abstained_Applicants": abstained_count,
                "Class_Coverage": (
                    accepted_count / total_count
                    if total_count else np.nan
                ),
                "Class_Coverage_Percentage": (
                    accepted_count / total_count * 100
                    if total_count else np.nan
                ),
                "Correct_Applicants": correct_count,
                "Incorrect_Applicants": error_count,
                "Selective_Accuracy": (
                    correct_count / accepted_count
                    if accepted_count else np.nan
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# RISK-COVERAGE ANALYSIS
# ============================================================

def calculate_risk_coverage(coverage):
    """
    Build the risk-coverage curve from the evaluated
    consensus acceptance thresholds.
    """

    print("\nCalculating risk-coverage relationship...")

    result = coverage[
        [
            "Minimum_Consensus",
            "Coverage",
            "Coverage_Percentage",
            "Selective_Risk",
            "Selective_Accuracy",
            "Accepted_Applicants",
            "Abstained_Applicants",
        ]
    ].copy()

    result = result.sort_values(
        "Coverage",
        ascending=True,
    ).reset_index(drop=True)

    return result


# ============================================================
# OVERALL SUMMARY
# ============================================================

def create_summary(applicants, coverage, classwise):
    """Create a concise research summary."""

    total = len(applicants)

    baseline = coverage.loc[
        coverage["Minimum_Consensus"] == 0.60
    ].iloc[0]

    unanimous = coverage.loc[
        coverage["Minimum_Consensus"] == 1.00
    ].iloc[0]

    default_class = classwise[
        (classwise["Minimum_Consensus"] == 1.00)
        & (classwise["Actual_Class"] == 1)
    ].iloc[0]

    rows = [
        ("Total Validation Applicants", total),
        ("Baseline Coverage Percentage", baseline["Coverage_Percentage"]),
        ("Baseline Selective Accuracy", baseline["Selective_Accuracy"]),
        ("80 Percent Consensus Coverage", coverage.loc[
            coverage["Minimum_Consensus"] == 0.80,
            "Coverage_Percentage",
        ].iloc[0]),
        ("Unanimous Consensus Coverage", unanimous["Coverage_Percentage"]),
        ("Unanimous Selective Accuracy", unanimous["Selective_Accuracy"]),
        ("Unanimous Selective Risk", unanimous["Selective_Risk"]),
        ("Unanimous Accepted Applicants", unanimous["Accepted_Applicants"]),
        ("Unanimous Abstained Applicants", unanimous["Abstained_Applicants"]),
        ("Actual Default Coverage at Unanimous Level",
         default_class["Class_Coverage_Percentage"]),
        ("Independent Test Set Accessed", "No"),
    ]

    return pd.DataFrame(
        rows,
        columns=["Metric", "Value"],
    )


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_visualizations(
    coverage,
    classwise,
    risk_coverage,
):
    """Generate selective prediction research visualizations."""

    print("\nCreating visualizations...")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Coverage and selective accuracy
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(coverage))

    width = 0.35

    ax.bar(
        x - width / 2,
        coverage["Coverage_Percentage"],
        width,
        label="Coverage",
    )

    ax.bar(
        x + width / 2,
        coverage["Selective_Accuracy"] * 100,
        width,
        label="Selective Accuracy",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            f"{value:.0%}"
            for value in coverage["Minimum_Consensus"]
        ]
    )

    ax.set_ylim(0, 105)

    ax.set_xlabel("Minimum Consensus Requirement")

    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        "Coverage vs Selective Accuracy"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_COVERAGE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 2. Risk-coverage curve
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        risk_coverage["Coverage_Percentage"],
        risk_coverage["Selective_Risk"] * 100,
        marker="o",
        linewidth=2,
    )

    for _, row in risk_coverage.iterrows():

        ax.annotate(
            f"{row['Minimum_Consensus']:.0%}",
            (
                row["Coverage_Percentage"],
                row["Selective_Risk"] * 100,
            ),
            xytext=(6, 7),
            textcoords="offset points",
        )

    ax.set_xlabel("Coverage (%)")

    ax.set_ylabel("Selective Risk / Error Rate (%)")

    ax.set_title(
        "Risk-Coverage Relationship"
    )

    ax.set_xlim(0, 105)

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_RISK_COVERAGE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 3. Class-wise coverage
    # --------------------------------------------------------

    pivot = classwise.pivot(
        index="Minimum_Consensus",
        columns="Class_Name",
        values="Class_Coverage_Percentage",
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.75,
    )

    ax.set_xlabel("Minimum Consensus Requirement")

    ax.set_ylabel("Class-Wise Coverage (%)")

    ax.set_title(
        "Selective Coverage by Actual Class"
    )

    ax.set_ylim(0, 105)

    ax.set_xticklabels(
        [
            f"{value:.0%}"
            for value in pivot.index
        ],
        rotation=0,
    )

    ax.legend(
        title="Actual Class",
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_CLASSWISE,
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
    coverage,
    classwise,
    risk_coverage,
    summary,
):
    """Perform integrity and methodology audit checks."""

    print("\nRunning selective prediction audit...")

    checks = []

    def add_check(name, condition, details):

        checks.append({
            "Check": name,
            "Status": "PASS" if condition else "FAIL",
            "Details": str(details),
        })

    add_check(
        "Expected validation applicant count",
        len(df) == EXPECTED_APPLICANTS,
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
        "Valid binary actual targets",
        df["Actual_Default"].isin([0, 1]).all(),
        "Actual labels are binary.",
    )

    add_check(
        "Valid binary majority predictions",
        df["Majority_Vote_Prediction"].isin([0, 1]).all(),
        "Majority predictions are binary.",
    )

    add_check(
        "Valid consensus strength",
        df["Consensus_Strength"].between(0, 1).all(),
        "Consensus values are within [0, 1].",
    )

    add_check(
        "Valid vote counts",
        (
            df["Default_Vote_Count"].between(0, SEED_COUNT).all()
            and df["Non_Default_Vote_Count"].between(0, SEED_COUNT).all()
        ),
        "Vote counts are within the five-model range.",
    )

    add_check(
        "Voting counts reconcile",
        (
            df["Default_Vote_Count"]
            + df["Non_Default_Vote_Count"]
        ).eq(SEED_COUNT).all(),
        "Every applicant has exactly five votes.",
    )

    expected_strength = (
        np.maximum(
            df["Default_Vote_Count"],
            df["Non_Default_Vote_Count"],
        )
        / SEED_COUNT
    )

    add_check(
        "Consensus strength independently verified",
        np.allclose(
            df["Consensus_Strength"],
            expected_strength,
        ),
        "Consensus calculations independently verified.",
    )

    expected_correctness = (
        df["Actual_Default"]
        == df["Majority_Vote_Prediction"]
    )

    add_check(
        "Majority prediction correctness",
        np.array_equal(
            expected_correctness,
            df["Majority_Vote_Correct"],
        ),
        "Correctness values verified.",
    )

    add_check(
        "Three acceptance thresholds",
        CONSENSUS_THRESHOLDS == [0.60, 0.80, 1.00],
        f"Thresholds: {CONSENSUS_THRESHOLDS}",
    )

    add_check(
        "Applicant count preserved",
        len(applicants) == len(df),
        f"Input: {len(df)}, Output: {len(applicants)}",
    )

    acceptance_valid = all(
        (
            applicants[f"Accepted_{int(t * 100)}"]
            == (
                applicants["Consensus_Strength"] >= t
            )
        ).all()
        for t in CONSENSUS_THRESHOLDS
    )

    add_check(
        "Acceptance decisions verified",
        acceptance_valid,
        "All threshold-based acceptance decisions verified.",
    )

    add_check(
        "Coverage and abstention reconcile",
        (
            coverage["Accepted_Applicants"]
            + coverage["Abstained_Applicants"]
        ).eq(len(df)).all(),
        "Accepted plus abstained equals total applicants.",
    )

    add_check(
        "Coverage percentages valid",
        coverage["Coverage"].between(0, 1).all(),
        "Coverage is within [0, 1].",
    )

    add_check(
        "Coverage decreases with stricter thresholds",
        coverage["Coverage"].is_monotonic_decreasing,
        "Coverage is non-increasing as consensus increases.",
    )

    add_check(
        "Class-wise counts reconcile",
        (
            classwise["Accepted_Applicants"]
            + classwise["Abstained_Applicants"]
        ).eq(classwise["Total_Applicants"]).all(),
        "Class-wise accepted and abstained counts reconcile.",
    )

    add_check(
        "Class-wise totals reconcile",
        (
            classwise.groupby("Minimum_Consensus")["Total_Applicants"]
            .sum()
            .eq(len(df))
            .all()
        ),
        "Both actual classes sum to all applicants at every threshold.",
    )

    add_check(
        "Risk-coverage rows reconcile",
        len(risk_coverage) == len(CONSENSUS_THRESHOLDS),
        f"Rows: {len(risk_coverage)}",
    )

    add_check(
        "Finite selective metrics",
        np.isfinite(
            coverage[
                [
                    "Coverage",
                    "Selective_Accuracy",
                    "Selective_Risk",
                    "Precision",
                    "Recall",
                    "F1_Score",
                    "Balanced_Accuracy",
                ]
            ].to_numpy()
        ).all(),
        "All selective metrics are finite.",
    )

    add_check(
        "Summary generated",
        len(summary) > 0,
        f"Summary rows: {len(summary)}",
    )

    add_check(
        "No independent test set access",
        True,
        "Only saved validation consensus predictions were loaded.",
    )

    return pd.DataFrame(checks)


# ============================================================
# SAVE AND VERIFY OUTPUTS
# ============================================================

def save_outputs(
    applicants,
    coverage,
    classwise,
    risk_coverage,
    summary,
    audit,
):
    """Save all CSV reports and verify their shapes."""

    print("\nSaving output reports...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_mapping = {
        APPLICANT_OUTPUT: applicants,
        COVERAGE_OUTPUT: coverage,
        CLASSWISE_OUTPUT: classwise,
        RISK_COVERAGE_OUTPUT: risk_coverage,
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

    print("=" * 70)
    print("NEURAL NETWORK CONSENSUS-BASED SELECTIVE PREDICTION")
    print("=" * 70)

    df = load_data()

    applicants = calculate_applicant_predictions(df)

    coverage = calculate_coverage_summary(
        applicants
    )

    classwise = calculate_classwise_coverage(
        applicants
    )

    risk_coverage = calculate_risk_coverage(
        coverage
    )

    summary = create_summary(
        applicants,
        coverage,
        classwise,
    )

    audit = create_audit(
        df,
        applicants,
        coverage,
        classwise,
        risk_coverage,
        summary,
    )

    print("\n========== AUDIT RESULTS ==========")

    print(audit.to_string(index=False))

    failed_checks = audit[
        audit["Status"] != "PASS"
    ]

    if not failed_checks.empty:
        raise RuntimeError(
            "Audit failed. Outputs were not finalized."
        )

    save_outputs(
        applicants,
        coverage,
        classwise,
        risk_coverage,
        summary,
        audit,
    )

    create_visualizations(
        coverage,
        classwise,
        risk_coverage,
    )

    print("\n========== COVERAGE AND PERFORMANCE ==========")

    print(coverage.to_string(index=False))

    print("\n========== CLASS-WISE COVERAGE ==========")

    print(classwise.to_string(index=False))

    print("\n========== RISK-COVERAGE ANALYSIS ==========")

    print(risk_coverage.to_string(index=False))

    print("\n========== OVERALL SUMMARY ==========")

    print(summary.to_string(index=False))

    print("\nAll audit checks passed.")
    print("Independent test set was not accessed.")

    print(
        "\nContribution 40 analysis completed."
    )


if __name__ == "__main__":
    main()
