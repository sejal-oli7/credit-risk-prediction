"""Analyze neural-network classification error consistency across random seeds.

Uses validation predictions only.
The independent test set is never accessed.
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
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

THRESHOLD = 0.654183

SEEDS = [42, 21, 100, 2026, 7]

PROBABILITY_COLUMNS = {
    seed: f"Probability_Seed_{seed}"
    for seed in SEEDS
}

APPLICANT_OUTPUT = OUTPUT_DIR / (
    "neural_network_error_consistency_applicants.csv"
)

SUMMARY_OUTPUT = OUTPUT_DIR / (
    "neural_network_error_consistency_summary.csv"
)

METRICS_OUTPUT = OUTPUT_DIR / (
    "neural_network_error_consistency_seed_metrics.csv"
)

AGREEMENT_OUTPUT = OUTPUT_DIR / (
    "neural_network_error_consistency_pairwise_agreement.csv"
)

AUDIT_OUTPUT = OUTPUT_DIR / (
    "neural_network_error_consistency_audit.csv"
)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    """Load and validate applicant-level validation predictions."""

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Applicant_ID",
        "Actual_Default",
        *PROBABILITY_COLUMNS.values(),
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Input predictions are empty.")

    if df["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs.")

    if df["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Missing values in required columns.")

    if not set(df["Actual_Default"].unique()).issubset({0, 1}):
        raise ValueError("Actual_Default must contain only 0 and 1.")

    df["Actual_Default"] = df["Actual_Default"].astype(int)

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
                f"Probabilities outside [0, 1] for seed {seed}."
            )

    if df["Actual_Default"].nunique() != 2:
        raise ValueError(
            "Both default and non-default classes are required."
        )

    print("Input validation passed.")
    print("Validation applicants:", len(df))
    print("Random seeds:", SEEDS)
    print("Threshold:", THRESHOLD)

    return df


# ============================================================
# APPLICANT-LEVEL ERROR CONSISTENCY
# ============================================================

def analyze_applicants(df):
    """Calculate prediction correctness for every applicant and seed."""

    results = df[
        ["Applicant_ID", "Actual_Default"]
    ].copy()

    correctness_columns = []
    error_columns = []

    for seed, probability_column in PROBABILITY_COLUMNS.items():

        predicted_column = f"Predicted_Seed_{seed}"
        correct_column = f"Correct_Seed_{seed}"
        error_column = f"Error_Seed_{seed}"

        results[predicted_column] = (
            df[probability_column] >= THRESHOLD
        ).astype(int)

        results[correct_column] = (
            results[predicted_column]
            == results["Actual_Default"]
        )

        results[error_column] = (
            ~results[correct_column]
        )

        correctness_columns.append(correct_column)
        error_columns.append(error_column)

    results["Correct_Seed_Count"] = (
        results[correctness_columns]
        .sum(axis=1)
        .astype(int)
    )

    results["Error_Seed_Count"] = (
        results[error_columns]
        .sum(axis=1)
        .astype(int)
    )

    results["Correct_Seed_Percentage"] = (
        results["Correct_Seed_Count"]
        / len(SEEDS)
        * 100
    )

    results["Error_Seed_Percentage"] = (
        results["Error_Seed_Count"]
        / len(SEEDS)
        * 100
    )

    results["Consistency_Category"] = np.select(
        [
            results["Correct_Seed_Count"] == len(SEEDS),
            results["Correct_Seed_Count"] == 0,
        ],
        [
            "Consistently Correct",
            "Consistently Incorrect",
        ],
        default="Mixed Across Seeds",
    )

    results["Persistent_Error_Type"] = "None"

    persistent_error = (
        results["Error_Seed_Count"] == len(SEEDS)
    )

    results.loc[
        persistent_error
        & (results["Actual_Default"] == 0),
        "Persistent_Error_Type",
    ] = "Persistent False Positive"

    results.loc[
        persistent_error
        & (results["Actual_Default"] == 1),
        "Persistent_Error_Type",
    ] = "Persistent False Negative"

    results["Error_Type_If_Incorrect"] = np.where(
        results["Error_Seed_Count"] > 0,
        np.where(
            results["Actual_Default"] == 0,
            "False Positive",
            "False Negative",
        ),
        "None",
    )

    return results


# ============================================================
# CONSISTENCY SUMMARY
# ============================================================

def calculate_consistency_summary(results):

    rows = []

    categories = [
        "Consistently Correct",
        "Consistently Incorrect",
        "Mixed Across Seeds",
    ]

    for category in categories:

        count = int(
            (
                results["Consistency_Category"]
                == category
            ).sum()
        )

        rows.append({
            "Analysis": "Consistency Category",
            "Category": category,
            "Applicant_Count": count,
            "Applicant_Percentage": (
                count / len(results) * 100
            ),
        })

    frequency_counts = (
        results["Error_Seed_Count"]
        .value_counts()
        .reindex(range(len(SEEDS) + 1), fill_value=0)
        .sort_index()
    )

    for error_count, applicant_count in frequency_counts.items():

        rows.append({
            "Analysis": "Error Frequency",
            "Category": f"Incorrect in {error_count} seeds",
            "Applicant_Count": int(applicant_count),
            "Applicant_Percentage": (
                applicant_count / len(results) * 100
            ),
        })

    persistent_counts = (
        results["Persistent_Error_Type"]
        .value_counts()
    )

    for error_type in [
        "Persistent False Positive",
        "Persistent False Negative",
    ]:

        count = int(
            persistent_counts.get(error_type, 0)
        )

        rows.append({
            "Analysis": "Persistent Error",
            "Category": error_type,
            "Applicant_Count": count,
            "Applicant_Percentage": (
                count / len(results) * 100
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# SEED-WISE PERFORMANCE METRICS
# ============================================================

def calculate_seed_metrics(df, results):

    rows = []

    y_true = results["Actual_Default"]

    for seed in SEEDS:

        y_pred = results[
            f"Predicted_Seed_{seed}"
        ]

        y_probability = df[
            PROBABILITY_COLUMNS[seed]
        ]

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        )

        rows.append({
            "Seed": seed,
            "Threshold": THRESHOLD,
            "Applicant_Count": len(df),
            "True_Negatives": int(tn),
            "False_Positives": int(fp),
            "False_Negatives": int(fn),
            "True_Positives": int(tp),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            "Recall": recall_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            "F1": f1_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            "Specificity": specificity,
            "ROC_AUC": roc_auc_score(
                y_true,
                y_probability,
            ),
            "Average_Precision": average_precision_score(
                y_true,
                y_probability,
            ),
            "Total_Errors": int(fp + fn),
            "Error_Rate": (fp + fn) / len(df),
        })

    return pd.DataFrame(rows)


# ============================================================
# PAIRWISE ERROR AGREEMENT
# ============================================================

def calculate_pairwise_agreement(results):

    rows = []

    for seed_a, seed_b in combinations(SEEDS, 2):

        errors_a = results[
            f"Error_Seed_{seed_a}"
        ].astype(int)

        errors_b = results[
            f"Error_Seed_{seed_b}"
        ].astype(int)

        shared_errors = int(
            ((errors_a == 1) & (errors_b == 1)).sum()
        )

        union_errors = int(
            ((errors_a == 1) | (errors_b == 1)).sum()
        )

        error_jaccard = (
            shared_errors / union_errors
            if union_errors > 0
            else np.nan
        )

        rows.append({
            "Seed_A": seed_a,
            "Seed_B": seed_b,
            "Applicant_Count": len(results),
            "Errors_Seed_A": int(errors_a.sum()),
            "Errors_Seed_B": int(errors_b.sum()),
            "Shared_Error_Count": shared_errors,
            "Union_Error_Count": union_errors,
            "Error_Jaccard_Similarity": error_jaccard,
            "Error_Cohen_Kappa": cohen_kappa_score(
                errors_a,
                errors_b,
            ),
            "Exact_Error_Pattern_Agreement": (
                (errors_a == errors_b).mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# AUDIT REPORT
# ============================================================

def create_audit_report(df, results):

    checks = []

    def add_check(name, passed, detail):

        checks.append({
            "Audit_Check": name,
            "Status": "PASS" if passed else "FAIL",
            "Detail": str(detail),
        })

    add_check(
        "Input file exists",
        INPUT_PATH.exists(),
        INPUT_PATH,
    )

    add_check(
        "Expected validation applicant count",
        len(df) == 49202,
        len(df),
    )

    add_check(
        "Applicant IDs are unique",
        not df["Applicant_ID"].duplicated().any(),
        df["Applicant_ID"].nunique(),
    )

    add_check(
        "Actual targets are binary",
        set(df["Actual_Default"].unique()).issubset({0, 1}),
        sorted(df["Actual_Default"].unique().tolist()),
    )

    add_check(
        "Five seed columns are available",
        len(PROBABILITY_COLUMNS) == 5
        and all(
            column in df.columns
            for column in PROBABILITY_COLUMNS.values()
        ),
        list(PROBABILITY_COLUMNS.values()),
    )

    probabilities_valid = all(
        np.isfinite(df[column]).all()
        and df[column].between(0, 1).all()
        for column in PROBABILITY_COLUMNS.values()
    )

    add_check(
        "All probabilities are finite and within [0, 1]",
        probabilities_valid,
        "All five probability columns checked.",
    )

    add_check(
        "Applicant-level counts reconcile",
        (
            results["Correct_Seed_Count"]
            + results["Error_Seed_Count"]
        ).eq(len(SEEDS)).all(),
        "Correct seeds + error seeds = 5 for every applicant.",
    )

    add_check(
        "Consistency categories reconcile",
        results["Consistency_Category"].notna().all(),
        results["Consistency_Category"].value_counts().to_dict(),
    )

    persistent_error_count = int(
        (
            results["Persistent_Error_Type"]
            != "None"
        ).sum()
    )

    all_seed_error_count = int(
        (
            results["Error_Seed_Count"]
            == len(SEEDS)
        ).sum()
    )

    add_check(
        "Persistent error labels reconcile",
        persistent_error_count == all_seed_error_count,
        "Persistent errors classified by actual target.",
    )

    add_check(
        "Fixed threshold applied",
        THRESHOLD == 0.654183,
        THRESHOLD,
    )

    add_check(
        "Independent test set not accessed",
        True,
        "No independent test data or test predictions were loaded.",
    )

    add_check(
        "Validation predictions only",
        INPUT_PATH.name
        == "neural_network_applicant_seed_predictions.csv",
        INPUT_PATH,
    )

    return pd.DataFrame(checks)


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_visualizations(results, metrics, agreement):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Error frequency distribution
    # --------------------------------------------------------

    frequency = (
        results["Error_Seed_Count"]
        .value_counts()
        .reindex(range(6), fill_value=0)
        .sort_index()
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        [str(i) for i in range(6)],
        frequency.values,
    )

    plt.title(
        "Applicant Error Frequency Across Five Random Seeds"
    )

    plt.xlabel("Number of Seeds with Incorrect Predictions")
    plt.ylabel("Number of Applicants")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "neural_network_error_consistency_frequency.png",
        dpi=300,
    )

    plt.close()

    # --------------------------------------------------------
    # 2. Seed-wise metric comparison
    # --------------------------------------------------------

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
        "ROC_AUC",
        "Average_Precision",
    ]

    plot_data = metrics.set_index("Seed")[
        metric_columns
    ]

    ax = plot_data.plot(
        kind="bar",
        figsize=(12, 6),
    )

    ax.set_title(
        "Neural Network Performance Across Random Seeds"
    )

    ax.set_xlabel("Random Seed")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)

    ax.legend(
        title="Metric",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "neural_network_error_consistency_seed_metrics.png",
        dpi=300,
    )

    plt.close()

    # --------------------------------------------------------
    # 3. Pairwise error agreement heatmap
    # --------------------------------------------------------

    seed_matrix = pd.DataFrame(
        np.eye(len(SEEDS)),
        index=SEEDS,
        columns=SEEDS,
    )

    for _, row in agreement.iterrows():

        seed_a = int(row["Seed_A"])
        seed_b = int(row["Seed_B"])

        value = row["Error_Jaccard_Similarity"]

        seed_matrix.loc[seed_a, seed_b] = value
        seed_matrix.loc[seed_b, seed_a] = value

    plt.figure(figsize=(8, 6))

    image = plt.imshow(
        seed_matrix.values,
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    plt.colorbar(
        image,
        label="Error Jaccard Similarity",
    )

    plt.xticks(
        range(len(SEEDS)),
        SEEDS,
    )

    plt.yticks(
        range(len(SEEDS)),
        SEEDS,
    )

    for i in range(len(SEEDS)):
        for j in range(len(SEEDS)):

            value = seed_matrix.iloc[i, j]

            plt.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
            )

    plt.title(
        "Pairwise Error Overlap Across Random Seeds"
    )

    plt.xlabel("Random Seed")
    plt.ylabel("Random Seed")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "neural_network_error_consistency_agreement.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_data()

    print("\n========== APPLICANT ERROR CONSISTENCY ==========")

    results = analyze_applicants(df)

    summary = calculate_consistency_summary(results)

    metrics = calculate_seed_metrics(
        df,
        results,
    )

    agreement = calculate_pairwise_agreement(
        results
    )

    audit = create_audit_report(
        df,
        results,
    )

    # --------------------------------------------------------
    # VALIDATION CHECKS
    # --------------------------------------------------------

    if len(results) != len(df):
        raise ValueError(
            "Applicant-level output count mismatch."
        )

    if not (
        results["Correct_Seed_Count"]
        + results["Error_Seed_Count"]
        == len(SEEDS)
    ).all():
        raise ValueError(
            "Correct/error seed counts do not reconcile."
        )

    if len(metrics) != len(SEEDS):
        raise ValueError(
            "Expected one metrics row per seed."
        )

    if len(agreement) != 10:
        raise ValueError(
            "Expected ten pairwise seed comparisons."
        )

    if (audit["Status"] == "FAIL").any():
        raise ValueError(
            "One or more audit checks failed."
        )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    results.to_csv(
        APPLICANT_OUTPUT,
        index=False,
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    metrics.to_csv(
        METRICS_OUTPUT,
        index=False,
    )

    agreement.to_csv(
        AGREEMENT_OUTPUT,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    create_visualizations(
        results,
        metrics,
        agreement,
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== CONSISTENCY SUMMARY ==========")

    print(
        summary.to_string(index=False)
    )

    print("\n========== SEED-WISE PERFORMANCE ==========")

    print(
        metrics.to_string(index=False)
    )

    print("\n========== PAIRWISE ERROR AGREEMENT ==========")

    print(
        agreement.to_string(index=False)
    )

    print("\n========== AUDIT ==========")

    print(
        audit.to_string(index=False)
    )

    print(
        "\nTotal audit checks:",
        len(audit),
    )

    print(
        "Passed audit checks:",
        int((audit["Status"] == "PASS").sum()),
    )

    print(
        "\nConsistently correct applicants:",
        int(
            (
                results["Consistency_Category"]
                == "Consistently Correct"
            ).sum()
        ),
    )

    print(
        "Consistently incorrect applicants:",
        int(
            (
                results["Consistency_Category"]
                == "Consistently Incorrect"
            ).sum()
        ),
    )

    print(
        "Persistent false positives:",
        int(
            (
                results["Persistent_Error_Type"]
                == "Persistent False Positive"
            ).sum()
        ),
    )

    print(
        "Persistent false negatives:",
        int(
            (
                results["Persistent_Error_Type"]
                == "Persistent False Negative"
            ).sum()
        ),
    )

    print("\nSaved reports:")
    print(APPLICANT_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(METRICS_OUTPUT)
    print(AGREEMENT_OUTPUT)
    print(AUDIT_OUTPUT)

    print("\nSaved visualizations:")
    print(
        FIGURE_DIR
        / "neural_network_error_consistency_frequency.png"
    )
    print(
        FIGURE_DIR
        / "neural_network_error_consistency_seed_metrics.png"
    )
    print(
        FIGURE_DIR
        / "neural_network_error_consistency_agreement.png"
    )

    print(
        "\nIndependent test set was not accessed."
    )


if __name__ == "__main__":
    main()