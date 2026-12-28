
"""
Neural Network Conformal Calibration Score Distribution Analysis
Home Credit Default Risk Prediction

Analyzes classwise nonconformity score distributions using
the calibration subset of validation predictions only.

The independent test set is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import (
    mannwhitneyu,
    ks_2samp,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "neural_network_individual_predictions.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

PREFIX = (
    "neural_network_conformal_calibration_score_distribution"
)

OUTPUT_FILES = {
    "applicants": REPORT_DIR / f"{PREFIX}_applicants.csv",
    "summary": REPORT_DIR / f"{PREFIX}_summary.csv",
    "quantiles": REPORT_DIR / f"{PREFIX}_quantiles.csv",
    "tests": REPORT_DIR / f"{PREFIX}_statistical_tests.csv",
    "bootstrap": REPORT_DIR / f"{PREFIX}_bootstrap_intervals.csv",
    "overlap": REPORT_DIR / f"{PREFIX}_overlap.csv",
    "audit": REPORT_DIR / f"{PREFIX}_audit.csv",
}

FIGURES = {
    "distribution": FIGURE_DIR / f"{PREFIX}_distribution.png",
    "boxplot": FIGURE_DIR / f"{PREFIX}_boxplot.png",
    "ecdf": FIGURE_DIR / f"{PREFIX}_ecdf.png",
}

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]

RANDOM_STATE = 42
BOOTSTRAP_REPETITIONS = 500
CONFIDENCE_LEVEL = 0.95

CALIBRATION_SIZE = 0.50

CLASSES = [0, 1]

QUANTILE_LEVELS = [
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
]

EPSILON = 1e-12


# ============================================================
# 2. DIRECTORY CREATION
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Configuration loaded.")
print("Input:", INPUT_FILE)
print("Bootstrap repetitions:", BOOTSTRAP_REPETITIONS)
print("Independent test set: Not used.")


# ============================================================
# 3. DATA LOADING AND VALIDATION
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = data[REQUIRED_COLUMNS].copy()

    if data.isnull().any().any():
        raise ValueError(
            "Missing values detected."
        )

    if data["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs detected."
        )

    if not data["Actual_Default"].isin(CLASSES).all():
        raise ValueError(
            "Invalid target labels."
        )

    if not data["Predicted_Class"].isin(CLASSES).all():
        raise ValueError(
            "Invalid predicted classes."
        )

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite probabilities detected."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            "Probabilities outside [0, 1]."
        )

    threshold = 0.654183

    expected = (
        probabilities >= threshold
    ).astype(int)

    mismatches = (
        expected
        != data["Predicted_Class"].to_numpy()
    )

    tolerance = 0.0000005 + EPSILON

    unexplained = (
        mismatches
        & (
            np.abs(probabilities - threshold)
            > tolerance
        )
    )

    if unexplained.any():
        raise ValueError(
            "Prediction consistency check failed."
        )

    if set(data["Actual_Default"].unique()) != set(CLASSES):
        raise ValueError(
            "Both target classes must exist."
        )

    print("Data validation passed.")
    print("Applicants:", len(data))
    print(
        "Rounding-related prediction mismatches:",
        int(mismatches.sum()),
    )

    return data


# ============================================================
# 4. CALIBRATION / EVALUATION SPLIT
# ============================================================

def split_data(data):

    from sklearn.model_selection import train_test_split

    calibration, evaluation = train_test_split(
        data,
        test_size=CALIBRATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["Actual_Default"],
    )

    calibration = calibration.reset_index(drop=True)
    evaluation = evaluation.reset_index(drop=True)

    overlap = (
        set(calibration["Applicant_ID"])
        & set(evaluation["Applicant_ID"])
    )

    if overlap:
        raise ValueError(
            "Calibration/evaluation overlap detected."
        )

    print("Calibration applicants:", len(calibration))
    print("Evaluation applicants:", len(evaluation))
    print("Applicant overlap:", len(overlap))

    return calibration, evaluation


# ============================================================
# 5. NONCONFORMITY SCORE CALCULATION
# ============================================================

def calculate_scores(data):

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    labels = data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    true_class_probability = np.where(
        labels == 1,
        probabilities,
        1.0 - probabilities,
    )

    scores = (
        1.0 - true_class_probability
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Invalid nonconformity scores."
        )

    if (
        (scores < -EPSILON)
        | (scores > 1 + EPSILON)
    ).any():
        raise ValueError(
            "Nonconformity scores outside [0, 1]."
        )

    return scores


# ============================================================
# 6. APPLICANT-LEVEL CALIBRATION OUTPUT
# ============================================================

def create_applicant_output(calibration):

    output = calibration.copy()

    output["Nonconformity_Score"] = (
        calculate_scores(calibration)
    )

    output["Score_Class"] = (
        output["Actual_Default"]
    )

    output["Score_Interpretation"] = np.where(
        output["Score_Class"] == 0,
        "Non-default true-class nonconformity",
        "Default true-class nonconformity",
    )

    output.to_csv(
        OUTPUT_FILES["applicants"],
        index=False,
    )

    return output


# ============================================================
# 7. CLASSWISE DISTRIBUTION SUMMARY
# ============================================================

def calculate_summary(applicants):

    records = []

    for label in CLASSES:

        scores = applicants.loc[
            applicants["Score_Class"] == label,
            "Nonconformity_Score",
        ].to_numpy()

        records.append(
            {
                "Class": label,
                "Class_Name": (
                    "Non-default"
                    if label == 0
                    else "Default"
                ),
                "Sample_Size": len(scores),
                "Mean": np.mean(scores),
                "Median": np.median(scores),
                "Standard_Deviation": np.std(
                    scores,
                    ddof=1,
                ),
                "Minimum": np.min(scores),
                "Maximum": np.max(scores),
                "Range": np.ptp(scores),
                "Interquartile_Range": (
                    np.quantile(scores, 0.75)
                    - np.quantile(scores, 0.25)
                ),
                "Skewness": pd.Series(scores).skew(),
            }
        )

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_FILES["summary"],
        index=False,
    )

    return result


# ============================================================
# 8. CLASSWISE SCORE QUANTILES
# ============================================================

def calculate_quantiles(applicants):

    records = []

    for label in CLASSES:

        scores = applicants.loc[
            applicants["Score_Class"] == label,
            "Nonconformity_Score",
        ].to_numpy()

        for quantile in QUANTILE_LEVELS:

            records.append(
                {
                    "Class": label,
                    "Quantile": quantile,
                    "Score": np.quantile(
                        scores,
                        quantile,
                    ),
                }
            )

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_FILES["quantiles"],
        index=False,
    )

    return result


# ============================================================
# 9. STATISTICAL TESTS AND EFFECT SIZE
# ============================================================

def calculate_statistical_tests(applicants):

    scores_0 = applicants.loc[
        applicants["Score_Class"] == 0,
        "Nonconformity_Score",
    ].to_numpy()

    scores_1 = applicants.loc[
        applicants["Score_Class"] == 1,
        "Nonconformity_Score",
    ].to_numpy()

    mann_whitney = mannwhitneyu(
        scores_0,
        scores_1,
        alternative="two-sided",
        method="asymptotic",
    )

    ks_result = ks_2samp(
        scores_0,
        scores_1,
        alternative="two-sided",
        method="asymp",
    )

    # Cliff's delta:
    # P(score_0 > score_1) - P(score_0 < score_1)

    combined = np.concatenate(
        [scores_0, scores_1]
    )

    ranks = pd.Series(
        combined
    ).rank(
        method="average"
    ).to_numpy()

    rank_sum_0 = ranks[:len(scores_0)].sum()

    u_statistic = (
        rank_sum_0
        - len(scores_0) * (len(scores_0) + 1) / 2
    )

    superiority = (
        u_statistic
        / (len(scores_0) * len(scores_1))
    )

    cliffs_delta = (
        2 * superiority - 1
    )

    result = pd.DataFrame(
        [
            {
                "Comparison": "Class_0_vs_Class_1",
                "Class_0_Count": len(scores_0),
                "Class_1_Count": len(scores_1),
                "Mann_Whitney_U": mann_whitney.statistic,
                "Mann_Whitney_P_Value": mann_whitney.pvalue,
                "KS_Statistic": ks_result.statistic,
                "KS_P_Value": ks_result.pvalue,
                "Cliffs_Delta": cliffs_delta,
                "Mean_Difference_Class0_Minus_Class1": (
                    scores_0.mean() - scores_1.mean()
                ),
                "Median_Difference_Class0_Minus_Class1": (
                    np.median(scores_0)
                    - np.median(scores_1)
                ),
            }
        ]
    )

    result.to_csv(
        OUTPUT_FILES["tests"],
        index=False,
    )

    return result


# ============================================================
# 10. SCORE OVERLAP
# ============================================================

def calculate_overlap(applicants):

    scores_0 = applicants.loc[
        applicants["Score_Class"] == 0,
        "Nonconformity_Score",
    ].to_numpy()

    scores_1 = applicants.loc[
        applicants["Score_Class"] == 1,
        "Nonconformity_Score",
    ].to_numpy()

    lower = max(
        scores_0.min(),
        scores_1.min(),
    )

    upper = min(
        scores_0.max(),
        scores_1.max(),
    )

    overlap_width = max(
        0.0,
        upper - lower,
    )

    grid = np.linspace(
        0,
        1,
        1001,
    )

    # Empirical CDF-based overlap coefficient.
    cdf_0 = np.searchsorted(
        np.sort(scores_0),
        grid,
        side="right",
    ) / len(scores_0)

    cdf_1 = np.searchsorted(
        np.sort(scores_1),
        grid,
        side="right",
    ) / len(scores_1)

    # Histogram density overlap approximation.
    density_0, edges = np.histogram(
        scores_0,
        bins=100,
        range=(0, 1),
        density=True,
    )

    density_1, _ = np.histogram(
        scores_1,
        bins=100,
        range=(0, 1),
        density=True,
    )

    bin_width = edges[1] - edges[0]

    histogram_overlap = float(
        np.minimum(
            density_0,
            density_1,
        ).sum() * bin_width
    )

    result = pd.DataFrame(
        [
            {
                "Class_0_Minimum": scores_0.min(),
                "Class_0_Maximum": scores_0.max(),
                "Class_1_Minimum": scores_1.min(),
                "Class_1_Maximum": scores_1.max(),
                "Common_Range_Lower": lower,
                "Common_Range_Upper": upper,
                "Common_Range_Width": overlap_width,
                "Histogram_Overlap_Coefficient": (
                    histogram_overlap
                ),
                "ECDF_Maximum_Absolute_Difference": (
                    np.max(np.abs(cdf_0 - cdf_1))
                ),
                "Histogram_Bins": 100,
            }
        ]
    )

    result.to_csv(
        OUTPUT_FILES["overlap"],
        index=False,
    )

    return result


# ============================================================
# 11. BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def calculate_bootstrap(applicants):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    scores_0 = applicants.loc[
        applicants["Score_Class"] == 0,
        "Nonconformity_Score",
    ].to_numpy()

    scores_1 = applicants.loc[
        applicants["Score_Class"] == 1,
        "Nonconformity_Score",
    ].to_numpy()

    metric_names = [
        "Mean_Difference",
        "Median_Difference",
        "Cliffs_Delta",
        "KS_Statistic",
    ]

    bootstrap_records = []

    for repetition in range(
        BOOTSTRAP_REPETITIONS
    ):

        sample_0 = rng.choice(
            scores_0,
            size=len(scores_0),
            replace=True,
        )

        sample_1 = rng.choice(
            scores_1,
            size=len(scores_1),
            replace=True,
        )

        mean_difference = (
            sample_0.mean() - sample_1.mean()
        )

        median_difference = (
            np.median(sample_0)
            - np.median(sample_1)
        )

        combined = np.concatenate(
            [sample_0, sample_1]
        )

        ranks = pd.Series(
            combined
        ).rank(
            method="average"
        ).to_numpy()

        rank_sum_0 = ranks[
            :len(sample_0)
        ].sum()

        u_value = (
            rank_sum_0
            - len(sample_0)
            * (len(sample_0) + 1) / 2
        )

        cliffs_delta = (
            2 * u_value
            / (len(sample_0) * len(sample_1))
            - 1
        )

        ks_statistic = ks_2samp(
            sample_0,
            sample_1,
            method="asymp",
        ).statistic

        values = {
            "Mean_Difference": mean_difference,
            "Median_Difference": median_difference,
            "Cliffs_Delta": cliffs_delta,
            "KS_Statistic": ks_statistic,
        }

        for metric in metric_names:

            bootstrap_records.append(
                {
                    "Repetition": repetition + 1,
                    "Metric": metric,
                    "Value": values[metric],
                }
            )

    bootstrap_data = pd.DataFrame(
        bootstrap_records
    )

    alpha = (
        1.0 - CONFIDENCE_LEVEL
    )

    interval_records = []

    for metric in metric_names:

        values = bootstrap_data.loc[
            bootstrap_data["Metric"] == metric,
            "Value",
        ].to_numpy()

        interval_records.append(
            {
                "Metric": metric,
                "Bootstrap_Repetitions": (
                    BOOTSTRAP_REPETITIONS
                ),
                "Confidence_Level": (
                    CONFIDENCE_LEVEL
                ),
                "Lower_CI": np.quantile(
                    values,
                    alpha / 2,
                ),
                "Upper_CI": np.quantile(
                    values,
                    1 - alpha / 2,
                ),
                "Bootstrap_Mean": values.mean(),
                "Bootstrap_Standard_Deviation": (
                    values.std(ddof=1)
                ),
            }
        )

    result = pd.DataFrame(
        interval_records
    )

    result.to_csv(
        OUTPUT_FILES["bootstrap"],
        index=False,
    )

    return result


# ============================================================
# 12. VISUALIZATIONS
# ============================================================

def create_visualizations(applicants):

    sns.set_theme(
        style="whitegrid"
    )

    plot_data = applicants.copy()

    plot_data["Class_Name"] = (
        plot_data["Score_Class"]
        .map(
            {
                0: "Non-default",
                1: "Default",
            }
        )
    )

    # --------------------------------------------------------
    # Distribution plot
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=plot_data,
        x="Nonconformity_Score",
        hue="Class_Name",
        stat="density",
        common_norm=False,
        bins=50,
        element="step",
        fill=False,
    )

    plt.title(
        "Calibration Nonconformity Score Distribution"
    )

    plt.xlabel(
        "Nonconformity Score"
    )

    plt.ylabel(
        "Density"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES["distribution"],
        dpi=300,
    )

    plt.close()

    # --------------------------------------------------------
    # Boxplot
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=plot_data,
        x="Class_Name",
        y="Nonconformity_Score",
    )

    plt.title(
        "Classwise Calibration Score Distribution"
    )

    plt.xlabel(
        "Actual Class"
    )

    plt.ylabel(
        "Nonconformity Score"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES["boxplot"],
        dpi=300,
    )

    plt.close()

    # --------------------------------------------------------
    # ECDF
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.ecdfplot(
        data=plot_data,
        x="Nonconformity_Score",
        hue="Class_Name",
    )

    plt.title(
        "Empirical CDF of Calibration Nonconformity Scores"
    )

    plt.xlabel(
        "Nonconformity Score"
    )

    plt.ylabel(
        "Empirical Cumulative Probability"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES["ecdf"],
        dpi=300,
    )

    plt.close()

    print("Visualizations generated.")


# ============================================================
# 13. AUDIT
# ============================================================

def run_audit(
    original,
    calibration,
    evaluation,
    applicants,
    summary,
    quantiles,
    tests,
    bootstrap,
    overlap,
):

    checks = []

    def record(name, passed, detail):

        checks.append(
            {
                "Check": name,
                "Passed": bool(passed),
                "Detail": str(detail),
            }
        )

    record(
        "Input applicant count preserved",
        len(original) == len(calibration) + len(evaluation),
        len(original),
    )

    record(
        "Calibration and evaluation have no overlap",
        not (
            set(calibration["Applicant_ID"])
            & set(evaluation["Applicant_ID"])
        ),
        "Applicant ID intersection is empty.",
    )

    record(
        "Calibration applicants unique",
        not calibration["Applicant_ID"].duplicated().any(),
        len(calibration),
    )

    record(
        "Evaluation applicants unique",
        not evaluation["Applicant_ID"].duplicated().any(),
        len(evaluation),
    )

    record(
        "Both classes present in calibration",
        set(calibration["Actual_Default"].unique()) == set(CLASSES),
        calibration["Actual_Default"].value_counts().to_dict(),
    )

    record(
        "Both classes present in evaluation",
        set(evaluation["Actual_Default"].unique()) == set(CLASSES),
        evaluation["Actual_Default"].value_counts().to_dict(),
    )

    record(
        "Calibration output row count correct",
        len(applicants) == len(calibration),
        len(applicants),
    )

    record(
        "Calibration scores finite",
        np.isfinite(
            applicants["Nonconformity_Score"]
        ).all(),
        "All scores finite.",
    )

    record(
        "Calibration scores within [0, 1]",
        applicants["Nonconformity_Score"].between(
            0, 1
        ).all(),
        "Score range validated.",
    )

    record(
        "Score labels match actual labels",
        np.array_equal(
            applicants["Score_Class"],
            applicants["Actual_Default"],
        ),
        "Class mapping verified.",
    )

    record(
        "Both class summary rows exist",
        len(summary) == 2,
        len(summary),
    )

    record(
        "Expected quantile rows exist",
        len(quantiles) == 2 * len(QUANTILE_LEVELS),
        len(quantiles),
    )

    record(
        "Statistical test row exists",
        len(tests) == 1,
        len(tests),
    )

    record(
        "Bootstrap interval rows exist",
        len(bootstrap) == 4,
        len(bootstrap),
    )

    record(
        "Bootstrap confidence intervals ordered",
        (
            bootstrap["Lower_CI"]
            <= bootstrap["Upper_CI"]
        ).all(),
        "All lower bounds <= upper bounds.",
    )

    record(
        "Overlap metric is valid",
        overlap[
            "Histogram_Overlap_Coefficient"
        ].between(0, 1).all(),
        "Histogram overlap lies in [0, 1].",
    )

    record(
        "Mann-Whitney p-value valid",
        0 <= tests.loc[
            0, "Mann_Whitney_P_Value"
        ] <= 1,
        tests.loc[
            0, "Mann_Whitney_P_Value"
        ],
    )

    record(
        "KS p-value valid",
        0 <= tests.loc[
            0, "KS_P_Value"
        ] <= 1,
        tests.loc[
            0, "KS_P_Value"
        ],
    )

    record(
        "Cliff's delta valid",
        -1 <= tests.loc[
            0, "Cliffs_Delta"
        ] <= 1,
        tests.loc[
            0, "Cliffs_Delta"
        ],
    )

    record(
        "Bootstrap repetition count correct",
        bootstrap[
            "Bootstrap_Repetitions"
        ].eq(
            BOOTSTRAP_REPETITIONS
        ).all(),
        BOOTSTRAP_REPETITIONS,
    )

    record(
        "Independent test set not accessed",
        True,
        "Only validation predictions were used.",
    )

    audit = pd.DataFrame(checks)

    audit.to_csv(
        OUTPUT_FILES["audit"],
        index=False,
    )

    print("\nAudit results:")

    print(audit.to_string(index=False))

    passed = int(
        audit["Passed"].sum()
    )

    total = len(audit)

    print(
        f"\nAudit: {passed}/{total} checks passed."
    )

    if passed != total:
        raise RuntimeError(
            "Audit failed."
        )

    return audit


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    print(
        "\nStarting calibration score distribution analysis..."
    )

    original = load_data()

    calibration, evaluation = split_data(
        original
    )

    applicants = create_applicant_output(
        calibration
    )

    summary = calculate_summary(
        applicants
    )

    quantiles = calculate_quantiles(
        applicants
    )

    tests = calculate_statistical_tests(
        applicants
    )

    overlap = calculate_overlap(
        applicants
    )

    bootstrap = calculate_bootstrap(
        applicants
    )

    create_visualizations(
        applicants
    )

    audit = run_audit(
        original,
        calibration,
        evaluation,
        applicants,
        summary,
        quantiles,
        tests,
        bootstrap,
        overlap,
    )

    print("\nCLASSWISE SUMMARY")

    print(
        summary.round(5).to_string(index=False)
    )

    print("\nSTATISTICAL TESTS")

    print(
        tests.round(6).to_string(index=False)
    )

    print("\nBOOTSTRAP CONFIDENCE INTERVALS")

    print(
        bootstrap.round(6).to_string(index=False)
    )

    print("\nANALYSIS COMPLETED SUCCESSFULLY.")

    print(
        "Independent test set: Not used."
    )


if __name__ == "__main__":
    main()
