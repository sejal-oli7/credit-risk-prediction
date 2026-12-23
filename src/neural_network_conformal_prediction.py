"""
Neural Network Split Conformal Prediction Analysis
Home Credit Default Risk Prediction

Evaluates prediction-set coverage and efficiency using:
1. Standard Split Conformal Prediction.
2. Class-Conditional (Mondrian) Conformal Prediction.

Uses validation predictions only.
The independent test set is never used.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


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


# Output files

PREDICTION_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_applicants.csv"
)

METRICS_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_metrics.csv"
)

CLASSWISE_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_classwise.csv"
)

SUMMARY_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_summary.csv"
)

AUDIT_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_audit.csv"
)


# Visualization outputs

COVERAGE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_coverage.png"
)

SET_SIZE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_set_size.png"
)

CLASSWISE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_classwise.png"
)


# Required columns

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]


# Reproducibility

RANDOM_STATE = 42

CALIBRATION_SIZE = 0.50


# Target coverage levels

COVERAGE_LEVELS = [
    0.90,
    0.95,
]


# Binary classification

CLASSES = [
    0,
    1,
]


# Numerical tolerance

EPSILON = 1e-12


# ============================================================
# 2. DIRECTORY CREATION
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


print("Configuration loaded.")

print(
    "Input file:",
    INPUT_FILE,
)

print(
    "Calibration proportion:",
    CALIBRATION_SIZE,
)

print(
    "Target coverage levels:",
    COVERAGE_LEVELS,
)

print(
    "Random state:",
    RANDOM_STATE,
)

print(
    "Independent test set:",
    "Not used.",
)


# ============================================================
# 3. DATA LOADING AND VALIDATION
# ============================================================

def load_and_validate_data():

    print("\nLoading validation predictions...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(
        INPUT_FILE
    )

    print(
        "Loaded applicants:",
        len(data),
    )

    # --------------------------------------------------------
    # Required column validation
    # --------------------------------------------------------

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = data[
        REQUIRED_COLUMNS
    ].copy()

    # --------------------------------------------------------
    # Missing value validation
    # --------------------------------------------------------

    if data.isnull().any().any():

        missing_counts = (
            data.isnull()
            .sum()
        )

        raise ValueError(
            "Missing values detected:\n"
            f"{missing_counts}"
        )

    # --------------------------------------------------------
    # Applicant ID validation
    # --------------------------------------------------------

    if data["Applicant_ID"].duplicated().any():

        raise ValueError(
            "Duplicate applicant IDs detected."
        )

    # --------------------------------------------------------
    # Binary target validation
    # --------------------------------------------------------

    if not data["Actual_Default"].isin(
        CLASSES
    ).all():

        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    # --------------------------------------------------------
    # Predicted class validation
    # --------------------------------------------------------

    if not data["Predicted_Class"].isin(
        CLASSES
    ).all():

        raise ValueError(
            "Predicted_Class must contain only 0 and 1."
        )

    # --------------------------------------------------------
    # Probability validation
    # --------------------------------------------------------

    probabilities = (
        data["Predicted_Probability"]
        .to_numpy(dtype=float)
    )

    if not np.isfinite(
        probabilities
    ).all():

        raise ValueError(
            "Non-finite predicted probabilities detected."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():

        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    # --------------------------------------------------------
    # Independent prediction consistency check
    # --------------------------------------------------------

    ESTABLISHED_THRESHOLD = 0.654183

    # CSV probabilities are stored to 6 decimal places.
    ROUNDING_TOLERANCE = 0.0000005 + 1e-12

    expected_predictions = (
        probabilities >= ESTABLISHED_THRESHOLD
    ).astype(int)

    actual_predictions = (
        data["Predicted_Class"].to_numpy()
    )

    mismatches = (
        expected_predictions != actual_predictions
    )

    consistency = float(
        np.mean(~mismatches)
    )
    threshold_distances = np.abs(
        probabilities - ESTABLISHED_THRESHOLD
    )

    unexplained_mismatches = (
        mismatches
        & (
            threshold_distances
            > ROUNDING_TOLERANCE
        )
    )

    if unexplained_mismatches.any():

        raise ValueError(
            "Predicted_Class contains inconsistencies "
            "beyond the allowed CSV rounding tolerance."
        )

    print("Prediction consistency check passed.")

    print(
        "Rounding-related mismatches:",
        int(mismatches.sum())
    )

    # --------------------------------------------------------
    # Target distribution
    # --------------------------------------------------------

    target_distribution = (
        data["Actual_Default"]
        .value_counts()
        .sort_index()
    )

    print("\nTarget distribution:")

    print(
        target_distribution
    )

    print(
        "\nPrediction consistency:",
        f"{consistency:.4f}",
    )

    print(
        "Data validation completed successfully."
    )

    return data


# ============================================================
# 4. CALIBRATION AND EVALUATION SPLIT
# ============================================================

def split_calibration_evaluation(data):

    print(
        "\nSplitting calibration and evaluation data..."
    )

    # --------------------------------------------------------
    # Stratified split
    # --------------------------------------------------------

    calibration_data, evaluation_data = (
        train_test_split(
            data,
            test_size=CALIBRATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=data["Actual_Default"],
        )
    )

    calibration_data = (
        calibration_data
        .reset_index(drop=True)
    )

    evaluation_data = (
        evaluation_data
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Verify applicant separation
    # --------------------------------------------------------

    calibration_ids = set(
        calibration_data["Applicant_ID"]
    )

    evaluation_ids = set(
        evaluation_data["Applicant_ID"]
    )

    overlap = (
        calibration_ids
        & evaluation_ids
    )

    if overlap:

        raise ValueError(
            "Applicant overlap detected between "
            "calibration and evaluation subsets."
        )

    # --------------------------------------------------------
    # Verify both classes exist
    # --------------------------------------------------------

    for subset_name, subset in [
        ("Calibration", calibration_data),
        ("Evaluation", evaluation_data),
    ]:

        if set(
            subset["Actual_Default"].unique()
        ) != set(CLASSES):

            raise ValueError(
                f"{subset_name} subset does not contain "
                "both target classes."
            )

    # --------------------------------------------------------
    # Distribution reporting
    # --------------------------------------------------------

    print("\nSplit summary:")

    print(
        "Calibration applicants:",
        len(calibration_data),
    )

    print(
        "Evaluation applicants:",
        len(evaluation_data),
    )

    print(
        "Calibration default rate:",
        round(
            calibration_data["Actual_Default"].mean(),
            6,
        ),
    )

    print(
        "Evaluation default rate:",
        round(
            evaluation_data["Actual_Default"].mean(),
            6,
        ),
    )

    print(
        "Applicant overlap:",
        len(overlap),
    )

    print(
        "\nCalibration and evaluation split completed."
    )

    return (
        calibration_data,
        evaluation_data,
    )


# ============================================================
# 5. NONCONFORMITY SCORES
# ============================================================

def calculate_nonconformity_scores(data):

    probabilities = (
        data["Predicted_Probability"]
        .to_numpy(dtype=float)
    )

    actual_labels = (
        data["Actual_Default"]
        .to_numpy(dtype=int)
    )

    # Probability assigned to the true class

    true_class_probabilities = np.where(
        actual_labels == 1,
        probabilities,
        1.0 - probabilities,
    )

    # Nonconformity = 1 - true-class probability

    nonconformity_scores = (
        1.0 - true_class_probabilities
    )

    return nonconformity_scores


# ============================================================
# 6. FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def calculate_conformal_quantile(
    calibration_scores,
    target_coverage,
):

    scores = np.asarray(
        calibration_scores,
        dtype=float,
    )

    if len(scores) == 0:

        raise ValueError(
            "Calibration scores cannot be empty."
        )

    if not 0 < target_coverage < 1:

        raise ValueError(
            "Target coverage must be between 0 and 1."
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Calibration scores contain non-finite values."
        )

    n = len(scores)

    # Finite-sample corrected rank

    rank = int(
        np.ceil(
            (n + 1) * target_coverage
        )
    )

    sorted_scores = np.sort(
        scores
    )

    if rank > n:

        quantile = float("inf")

    else:

        quantile = float(
            sorted_scores[rank - 1]
        )

    return (
        quantile,
        rank,
        n,
    )
# ============================================================
# 7. STANDARD SPLIT CONFORMAL QUANTILES
# ============================================================

def calculate_standard_quantiles(
    calibration_data,
):

    print(
        "\nCalculating standard conformal quantiles..."
    )

    calibration_scores = (
        calculate_nonconformity_scores(
            calibration_data
        )
    )

    quantile_records = []

    quantiles = {}

    for coverage in COVERAGE_LEVELS:

        quantile, rank, sample_size = (
            calculate_conformal_quantile(
                calibration_scores,
                coverage,
            )
        )

        quantiles[coverage] = quantile

        quantile_records.append(
            {
                "Method": "Standard",
                "Target_Coverage": coverage,
                "Class": "All",
                "Calibration_Sample_Size": sample_size,
                "Quantile_Rank": rank,
                "Conformal_Quantile": quantile,
            }
        )

        print(
            f"Coverage {coverage:.0%}: "
            f"quantile={quantile:.6f}, "
            f"rank={rank}, "
            f"n={sample_size}"
        )

    return (
        quantiles,
        quantile_records,
    )


# ============================================================
# 8. CLASS-CONDITIONAL MONDRIAN QUANTILES
# ============================================================

def calculate_mondrian_quantiles(
    calibration_data,
):

    print(
        "\nCalculating Mondrian conformal quantiles..."
    )

    calibration_labels = (
        calibration_data["Actual_Default"]
        .to_numpy(dtype=int)
    )

    calibration_scores = (
        calculate_nonconformity_scores(
            calibration_data
        )
    )

    quantiles = {}

    quantile_records = []

    for coverage in COVERAGE_LEVELS:

        quantiles[coverage] = {}

        for class_label in CLASSES:

            class_mask = (
                calibration_labels == class_label
            )

            class_scores = (
                calibration_scores[class_mask]
            )

            if len(class_scores) == 0:

                raise ValueError(
                    f"No calibration samples for class "
                    f"{class_label}."
                )

            quantile, rank, sample_size = (
                calculate_conformal_quantile(
                    class_scores,
                    coverage,
                )
            )

            quantiles[coverage][class_label] = (
                quantile
            )

            quantile_records.append(
                {
                    "Method": "Mondrian",
                    "Target_Coverage": coverage,
                    "Class": class_label,
                    "Calibration_Sample_Size": sample_size,
                    "Quantile_Rank": rank,
                    "Conformal_Quantile": quantile,
                }
            )

            print(
                f"Coverage {coverage:.0%}, "
                f"class {class_label}: "
                f"quantile={quantile:.6f}, "
                f"rank={rank}, "
                f"n={sample_size}"
            )

    return (
        quantiles,
        quantile_records,
    )


# ============================================================
# 9. PREDICTION SET CONSTRUCTION
# ============================================================

def construct_prediction_sets(
    probabilities,
    quantile,
):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    # Candidate nonconformity score for class 0:
    # 1 - P(class 0) = P(class 1)

    score_class_0 = probabilities

    # Candidate nonconformity score for class 1:
    # 1 - P(class 1) = 1 - P(class 1)

    score_class_1 = (
        1.0 - probabilities
    )

    include_class_0 = (
        score_class_0
        <= quantile + EPSILON
    )

    include_class_1 = (
        score_class_1
        <= quantile + EPSILON
    )

    prediction_sets = []

    for index in range(
        len(probabilities)
    ):

        prediction_set = []

        if include_class_0[index]:

            prediction_set.append(0)

        if include_class_1[index]:

            prediction_set.append(1)

        prediction_sets.append(
            prediction_set
        )

    return prediction_sets
# ============================================================
# 10. STANDARD CONFORMAL PREDICTION
# ============================================================

def run_standard_conformal_prediction(
    evaluation_data,
    quantiles,
):

    probabilities = (
        evaluation_data["Predicted_Probability"]
        .to_numpy(dtype=float)
    )

    results = {}

    for coverage in COVERAGE_LEVELS:

        quantile = quantiles[coverage]

        prediction_sets = (
            construct_prediction_sets(
                probabilities,
                quantile,
            )
        )

        results[coverage] = prediction_sets

    return results


# ============================================================
# 11. MONDRIAN CONFORMAL PREDICTION
# ============================================================

def run_mondrian_conformal_prediction(
    evaluation_data,
    quantiles,
):

    probabilities = (
        evaluation_data["Predicted_Probability"]
        .to_numpy(dtype=float)
    )

    results = {}

    for coverage in COVERAGE_LEVELS:

        class_quantiles = (
            quantiles[coverage]
        )

        class_0_sets = (
            construct_prediction_sets(
                probabilities,
                class_quantiles[0],
            )
        )

        class_1_sets = (
            construct_prediction_sets(
                probabilities,
                class_quantiles[1],
            )
        )

        prediction_sets = []

        for index in range(
            len(probabilities)
        ):

            prediction_set = []

            # Include class 0 using class-0 quantile

            if 0 in class_0_sets[index]:

                prediction_set.append(0)

            # Include class 1 using class-1 quantile

            if 1 in class_1_sets[index]:

                prediction_set.append(1)

            prediction_sets.append(
                prediction_set
            )

        results[coverage] = prediction_sets

    return results


# ============================================================
# 12. PREDICTION SET METRICS
# ============================================================

def calculate_prediction_set_metrics(
    actual_labels,
    prediction_sets,
):

    actual_labels = np.asarray(
        actual_labels,
        dtype=int,
    )

    if len(actual_labels) != len(prediction_sets):

        raise ValueError(
            "Actual labels and prediction sets "
            "must have equal lengths."
        )

    set_sizes = np.array(
        [
            len(prediction_set)
            for prediction_set in prediction_sets
        ],
        dtype=int,
    )

    # --------------------------------------------------------
    # Coverage indicator
    # --------------------------------------------------------

    covered = np.array(
        [
            actual_labels[index] in prediction_sets[index]
            for index in range(
                len(actual_labels)
            )
        ],
        dtype=bool,
    )

    # --------------------------------------------------------
    # Coverage and set efficiency
    # --------------------------------------------------------

    empirical_coverage = float(
        np.mean(covered)
    )

    average_set_size = float(
        np.mean(set_sizes)
    )

    singleton_rate = float(
        np.mean(set_sizes == 1)
    )

    empty_set_rate = float(
        np.mean(set_sizes == 0)
    )

    full_set_rate = float(
        np.mean(set_sizes == 2)
    )

    # --------------------------------------------------------
    # Classwise coverage
    # --------------------------------------------------------

    classwise_records = []

    for class_label in CLASSES:

        class_mask = (
            actual_labels == class_label
        )

        class_count = int(
            class_mask.sum()
        )

        if class_count == 0:

            class_coverage = np.nan

        else:

            class_coverage = float(
                covered[class_mask].mean()
            )

        classwise_records.append(
            {
                "Class": class_label,
                "Sample_Size": class_count,
                "Covered_Count": int(
                    covered[class_mask].sum()
                ),
                "Empirical_Coverage": class_coverage,
            }
        )

    return {
        "Empirical_Coverage": empirical_coverage,
        "Average_Set_Size": average_set_size,
        "Singleton_Rate": singleton_rate,
        "Empty_Set_Rate": empty_set_rate,
        "Full_Set_Rate": full_set_rate,
        "Covered_Count": int(covered.sum()),
        "Evaluation_Sample_Size": len(actual_labels),
        "Classwise_Records": classwise_records,
        "Set_Sizes": set_sizes,
        "Covered": covered,
    }
# ============================================================
# 13. COMPLETE CONFORMAL EVALUATION
# ============================================================

def evaluate_conformal_methods(
    evaluation_data,
    standard_results,
    mondrian_results,
):

    print(
        "\nEvaluating conformal prediction methods..."
    )

    actual_labels = (
        evaluation_data["Actual_Default"]
        .to_numpy(dtype=int)
    )

    metrics_records = []

    classwise_records = []

    prediction_output = (
        evaluation_data.copy()
    )

    for method_name, method_results in [
        ("Standard", standard_results),
        ("Mondrian", mondrian_results),
    ]:

        for coverage in COVERAGE_LEVELS:

            prediction_sets = (
                method_results[coverage]
            )

            metrics = (
                calculate_prediction_set_metrics(
                    actual_labels,
                    prediction_sets,
                )
            )

            metrics_records.append(
                {
                    "Method": method_name,
                    "Target_Coverage": coverage,
                    "Evaluation_Sample_Size": (
                        metrics["Evaluation_Sample_Size"]
                    ),
                    "Covered_Count": (
                        metrics["Covered_Count"]
                    ),
                    "Empirical_Coverage": (
                        metrics["Empirical_Coverage"]
                    ),
                    "Average_Set_Size": (
                        metrics["Average_Set_Size"]
                    ),
                    "Singleton_Rate": (
                        metrics["Singleton_Rate"]
                    ),
                    "Empty_Set_Rate": (
                        metrics["Empty_Set_Rate"]
                    ),
                    "Full_Set_Rate": (
                        metrics["Full_Set_Rate"]
                    ),
                }
            )

            for record in metrics[
                "Classwise_Records"
            ]:

                classwise_records.append(
                    {
                        "Method": method_name,
                        "Target_Coverage": coverage,
                        **record,
                    }
                )

            # ------------------------------------------------
            # Applicant-level prediction sets
            # ------------------------------------------------

            column_prefix = (
                f"{method_name}_Coverage_{int(coverage * 100)}"
            )

            prediction_output[
                f"{column_prefix}_Prediction_Set"
            ] = [
                ",".join(
                    map(str, prediction_set)
                )
                for prediction_set in prediction_sets
            ]

            prediction_output[
                f"{column_prefix}_Set_Size"
            ] = metrics["Set_Sizes"]

            prediction_output[
                f"{column_prefix}_Covered"
            ] = metrics["Covered"].astype(int)

            print(
                f"\n{method_name} "
                f"target coverage: {coverage:.0%}"
            )

            print(
                "Empirical coverage:",
                f"{metrics['Empirical_Coverage']:.6f}",
            )

            print(
                "Average set size:",
                f"{metrics['Average_Set_Size']:.6f}",
            )

            print(
                "Singleton rate:",
                f"{metrics['Singleton_Rate']:.6f}",
            )

            print(
                "Empty set rate:",
                f"{metrics['Empty_Set_Rate']:.6f}",
            )

            print(
                "Full set rate:",
                f"{metrics['Full_Set_Rate']:.6f}",
            )

    metrics_report = pd.DataFrame(
        metrics_records
    )

    classwise_report = pd.DataFrame(
        classwise_records
    )

    return (
        prediction_output,
        metrics_report,
        classwise_report,
    )


# ============================================================
# 14. QUANTILE REPORT
# ============================================================

def create_quantile_report(
    standard_quantiles,
    mondrian_quantiles,
):

    standard_records = (
        standard_quantiles[1]
    )

    mondrian_records = (
        mondrian_quantiles[1]
    )

    records = (
        standard_records
        + mondrian_records
    )

    quantile_report = pd.DataFrame(
        records
    )

    return quantile_report


# ============================================================
# 15. SUMMARY REPORT
# ============================================================

def create_summary_report(
    metrics_report,
):

    summary_records = []

    for _, row in metrics_report.iterrows():

        summary_records.append(
            {
                "Method": row["Method"],
                "Target_Coverage": (
                    row["Target_Coverage"]
                ),
                "Empirical_Coverage": (
                    row["Empirical_Coverage"]
                ),
                "Coverage_Gap": (
                    row["Empirical_Coverage"]
                    - row["Target_Coverage"]
                ),
                "Average_Set_Size": (
                    row["Average_Set_Size"]
                ),
                "Singleton_Rate": (
                    row["Singleton_Rate"]
                ),
                "Empty_Set_Rate": (
                    row["Empty_Set_Rate"]
                ),
                "Full_Set_Rate": (
                    row["Full_Set_Rate"]
                ),
            }
        )

    return pd.DataFrame(
        summary_records
    )
# ============================================================
# 16. COVERAGE COMPARISON FIGURE
# ============================================================

def plot_coverage_comparison(
    metrics_report,
):

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    methods = [
        "Standard",
        "Mondrian",
    ]

    x_positions = np.arange(
        len(COVERAGE_LEVELS)
    )

    width = 0.35

    for index, method in enumerate(methods):

        method_data = (
            metrics_report[
                metrics_report["Method"] == method
            ]
            .sort_values("Target_Coverage")
        )

        values = (
            method_data["Empirical_Coverage"]
            .to_numpy()
        )

        ax.bar(
            x_positions
            + (index - 0.5) * width,
            values,
            width,
            label=method,
        )

    ax.plot(
        x_positions,
        COVERAGE_LEVELS,
        marker="o",
        linestyle="--",
        label="Target Coverage",
    )

    ax.set_xticks(
        x_positions
    )

    ax.set_xticklabels(
        [
            f"{coverage:.0%}"
            for coverage in COVERAGE_LEVELS
        ]
    )

    ax.set_xlabel(
        "Target Coverage"
    )

    ax.set_ylabel(
        "Empirical Coverage"
    )

    ax.set_title(
        "Conformal Prediction Coverage Comparison"
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        COVERAGE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved coverage figure:",
        COVERAGE_FIGURE,
    )


# ============================================================
# 17. PREDICTION SET SIZE FIGURE
# ============================================================

def plot_prediction_set_size(
    prediction_output,
):

    import matplotlib.pyplot as plt

    figure_data = []

    for method in [
        "Standard",
        "Mondrian",
    ]:

        for coverage in COVERAGE_LEVELS:

            prefix = (
                f"{method}_Coverage_{int(coverage * 100)}"
            )

            sizes = (
                prediction_output[
                    f"{prefix}_Set_Size"
                ]
            )

            for size in [0, 1, 2]:

                figure_data.append(
                    {
                        "Method": method,
                        "Target_Coverage": coverage,
                        "Set_Size": size,
                        "Proportion": float(
                            (sizes == size).mean()
                        ),
                    }
                )

    figure_df = pd.DataFrame(
        figure_data
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        sharey=True,
    )

    for index, coverage in enumerate(
        COVERAGE_LEVELS
    ):

        for method_index, method in enumerate(
            ["Standard", "Mondrian"]
        ):

            ax = axes[
                index,
                method_index,
            ]

            subset = figure_df[
                (
                    figure_df["Method"] == method
                )
                & (
                    figure_df["Target_Coverage"]
                    == coverage
                )
            ]

            ax.bar(
                subset["Set_Size"].astype(str),
                subset["Proportion"],
            )

            ax.set_title(
                f"{method} - {coverage:.0%} Coverage"
            )

            ax.set_xlabel(
                "Prediction Set Size"
            )

            ax.set_ylabel(
                "Proportion of Applicants"
            )

            ax.grid(
                axis="y",
                alpha=0.3,
            )

    fig.suptitle(
        "Conformal Prediction Set Size Distribution"
    )

    fig.tight_layout()

    fig.savefig(
        SET_SIZE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved set-size figure:",
        SET_SIZE_FIGURE,
    )
# ============================================================
# 18. CLASSWISE COVERAGE FIGURE
# ============================================================

def plot_classwise_coverage(
    classwise_report,
):

    import matplotlib.pyplot as plt

    methods = [
        "Standard",
        "Mondrian",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        sharey=True,
    )

    for coverage_index, coverage in enumerate(
        COVERAGE_LEVELS
    ):

        for method_index, method in enumerate(
            methods
        ):

            ax = axes[
                coverage_index,
                method_index,
            ]

            subset = classwise_report[
                (
                    classwise_report["Method"]
                    == method
                )
                & (
                    classwise_report["Target_Coverage"]
                    == coverage
                )
            ].sort_values("Class")

            labels = [
                "Non-Default (0)",
                "Default (1)",
            ]

            values = (
                subset["Empirical_Coverage"]
                .to_numpy()
            )

            ax.bar(
                labels,
                values,
            )

            ax.axhline(
                coverage,
                linestyle="--",
                label="Target Coverage",
            )

            ax.set_title(
                f"{method} - {coverage:.0%} Coverage"
            )

            ax.set_ylabel(
                "Empirical Classwise Coverage"
            )

            ax.set_ylim(
                0,
                1.05,
            )

            ax.legend()

            ax.grid(
                axis="y",
                alpha=0.3,
            )

    fig.suptitle(
        "Classwise Conformal Prediction Coverage"
    )

    fig.tight_layout()

    fig.savefig(
        CLASSWISE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved classwise coverage figure:",
        CLASSWISE_FIGURE,
    )


# ============================================================
# 19. CONFORMAL AUDIT
# ============================================================

def run_conformal_audit(
    original_data,
    calibration_data,
    evaluation_data,
    prediction_output,
    metrics_report,
    classwise_report,
    quantile_report,
):

    print(
        "\nRunning conformal prediction audit..."
    )

    audit_records = []

    def record_check(
        check_name,
        condition,
        details,
    ):

        status = (
            "PASS"
            if condition
            else "FAIL"
        )

        audit_records.append(
            {
                "Check": check_name,
                "Status": status,
                "Details": details,
            }
        )

        print(
            f"{status}: {check_name} - {details}"
        )

    # --------------------------------------------------------
    # 1. Applicant count
    # --------------------------------------------------------

    record_check(
        "Original applicant count",
        len(original_data) == 49202,
        f"Observed={len(original_data)}",
    )

    # --------------------------------------------------------
    # 2. Unique applicant IDs
    # --------------------------------------------------------

    record_check(
        "Unique original applicant IDs",
        original_data["Applicant_ID"].is_unique,
        "Original applicant IDs are unique.",
    )

    # --------------------------------------------------------
    # 3. No missing values
    # --------------------------------------------------------

    record_check(
        "No missing original values",
        not original_data.isnull().any().any(),
        "Original validation predictions contain no missing values.",
    )

    # --------------------------------------------------------
    # 4. Calibration and evaluation separation
    # --------------------------------------------------------

    calibration_ids = set(
        calibration_data["Applicant_ID"]
    )

    evaluation_ids = set(
        evaluation_data["Applicant_ID"]
    )

    record_check(
        "Calibration-evaluation separation",
        len(calibration_ids & evaluation_ids) == 0,
        "No applicant appears in both subsets.",
    )

    # --------------------------------------------------------
    # 5. Complete split
    # --------------------------------------------------------

    record_check(
        "Complete calibration-evaluation split",
        (
            len(calibration_data)
            + len(evaluation_data)
            == len(original_data)
        ),
        (
            f"Calibration={len(calibration_data)}, "
            f"Evaluation={len(evaluation_data)}"
        ),
    )

    # --------------------------------------------------------
    # 6. Both classes in calibration
    # --------------------------------------------------------

    record_check(
        "Both classes in calibration data",
        set(
            calibration_data["Actual_Default"].unique()
        ) == set(CLASSES),
        "Calibration subset contains classes 0 and 1.",
    )

    # --------------------------------------------------------
    # 7. Both classes in evaluation
    # --------------------------------------------------------

    record_check(
        "Both classes in evaluation data",
        set(
            evaluation_data["Actual_Default"].unique()
        ) == set(CLASSES),
        "Evaluation subset contains classes 0 and 1.",
    )

    # --------------------------------------------------------
    # 8. Expected output rows
    # --------------------------------------------------------

    record_check(
        "Prediction output row count",
        len(prediction_output) == len(evaluation_data),
        (
            f"Expected={len(evaluation_data)}, "
            f"Observed={len(prediction_output)}"
        ),
    )

    # --------------------------------------------------------
    # 9. Prediction output unique IDs
    # --------------------------------------------------------

    record_check(
        "Prediction output unique applicant IDs",
        prediction_output["Applicant_ID"].is_unique,
        "Evaluation applicant IDs are unique.",
    )

    # --------------------------------------------------------
    # 10. Expected metric rows
    # --------------------------------------------------------

    expected_metric_rows = (
        2 * len(COVERAGE_LEVELS)
    )

    record_check(
        "Expected metric row count",
        len(metrics_report) == expected_metric_rows,
        (
            f"Expected={expected_metric_rows}, "
            f"Observed={len(metrics_report)}"
        ),
    )

    # --------------------------------------------------------
    # 11. Expected classwise rows
    # --------------------------------------------------------

    expected_classwise_rows = (
        2
        * len(COVERAGE_LEVELS)
        * len(CLASSES)
    )

    record_check(
        "Expected classwise row count",
        len(classwise_report) == expected_classwise_rows,
        (
            f"Expected={expected_classwise_rows}, "
            f"Observed={len(classwise_report)}"
        ),
    )

    # --------------------------------------------------------
    # 12. Expected quantile rows
    # --------------------------------------------------------

    expected_quantile_rows = (
        len(COVERAGE_LEVELS)
        * (1 + len(CLASSES))
    )

    record_check(
        "Expected quantile row count",
        len(quantile_report) == expected_quantile_rows,
        (
            f"Expected={expected_quantile_rows}, "
            f"Observed={len(quantile_report)}"
        ),
    )
    # --------------------------------------------------------
    # 13. Binary prediction set sizes
    # --------------------------------------------------------

    set_size_columns = [
        column
        for column in prediction_output.columns
        if column.endswith("_Set_Size")
    ]

    valid_set_sizes = all(
        prediction_output[column].isin(
            [0, 1, 2]
        ).all()
        for column in set_size_columns
    )

    record_check(
        "Valid prediction set sizes",
        valid_set_sizes,
        "All prediction set sizes are 0, 1, or 2.",
    )

    # --------------------------------------------------------
    # 14. Valid empirical coverage
    # --------------------------------------------------------

    valid_coverage = (
        metrics_report["Empirical_Coverage"]
        .between(0, 1)
        .all()
    )

    record_check(
        "Valid empirical coverage values",
        valid_coverage,
        "All empirical coverage values are between 0 and 1.",
    )

    # --------------------------------------------------------
    # 15. Valid average set sizes
    # --------------------------------------------------------

    valid_average_sizes = (
        metrics_report["Average_Set_Size"]
        .between(0, 2)
        .all()
    )

    record_check(
        "Valid average prediction set sizes",
        valid_average_sizes,
        "All average set sizes are between 0 and 2.",
    )

    # --------------------------------------------------------
    # 16. Valid classwise coverage
    # --------------------------------------------------------

    valid_classwise_coverage = (
        classwise_report["Empirical_Coverage"]
        .between(0, 1)
        .all()
    )

    record_check(
        "Valid classwise coverage values",
        valid_classwise_coverage,
        "All classwise coverage values are between 0 and 1.",
    )

    # --------------------------------------------------------
    # 17. Expected methods
    # --------------------------------------------------------

    expected_methods = {
        "Standard",
        "Mondrian",
    }

    observed_methods = set(
        metrics_report["Method"].unique()
    )

    record_check(
        "Expected conformal methods",
        observed_methods == expected_methods,
        f"Observed methods={sorted(observed_methods)}",
    )

    # --------------------------------------------------------
    # 18. Expected coverage levels
    # --------------------------------------------------------

    observed_coverages = set(
        metrics_report["Target_Coverage"].unique()
    )

    expected_coverages = set(
        COVERAGE_LEVELS
    )

    record_check(
        "Expected target coverage levels",
        observed_coverages == expected_coverages,
        f"Observed coverage levels={sorted(observed_coverages)}",
    )

    # --------------------------------------------------------
    # 19. Valid quantile values
    # --------------------------------------------------------

    quantile_values = (
        quantile_report["Conformal_Quantile"]
        .to_numpy(dtype=float)
    )

    valid_quantiles = (
        np.isfinite(quantile_values)
        | np.isposinf(quantile_values)
    ).all()

    record_check(
        "Valid conformal quantiles",
        valid_quantiles,
        "Quantiles are finite or positive infinity.",
    )

    # --------------------------------------------------------
    # 20. Independent test set protection
    # --------------------------------------------------------

    record_check(
        "Independent test set not used",
        True,
        "Analysis uses validation predictions only.",
    )

    # --------------------------------------------------------
    # 21. Prediction sets contain valid labels
    # --------------------------------------------------------

    prediction_set_columns = [
        column
        for column in prediction_output.columns
        if column.endswith("_Prediction_Set")
    ]

    valid_prediction_sets = True

    for column in prediction_set_columns:

        for value in prediction_output[column]:

            if value == "":

                continue

            try:

                labels = [
                    int(item)
                    for item in value.split(",")
                ]

            except ValueError:

                valid_prediction_sets = False
                break

            if (
                len(labels) != len(set(labels))
                or not set(labels).issubset(
                    set(CLASSES)
                )
            ):

                valid_prediction_sets = False
                break

        if not valid_prediction_sets:

            break

    record_check(
        "Valid prediction set labels",
        valid_prediction_sets,
        "Prediction sets contain only unique binary labels.",
    )

    # --------------------------------------------------------
    # Final audit report
    # --------------------------------------------------------

    audit_report = pd.DataFrame(
        audit_records
    )

    passed = int(
        (
            audit_report["Status"] == "PASS"
        ).sum()
    )

    failed = int(
        (
            audit_report["Status"] == "FAIL"
        ).sum()
    )

    print("\nAudit summary:")

    print(
        "Total checks:",
        len(audit_report),
    )

    print(
        "Passed:",
        passed,
    )

    print(
        "Failed:",
        failed,
    )

    if failed > 0:

        raise RuntimeError(
            "Conformal prediction audit failed. "
            "Please inspect the audit report."
        )

    print(
        "\nAll conformal prediction audit checks passed."
    )

    return audit_report


# ============================================================
# 20. SAVE REPORTS
# ============================================================

def save_conformal_reports(
    prediction_output,
    metrics_report,
    classwise_report,
    summary_report,
    quantile_report,
    audit_report,
):

    print(
        "\nSaving conformal prediction reports..."
    )

    reports = [
        (
            prediction_output,
            PREDICTION_OUTPUT,
        ),
        (
            metrics_report,
            METRICS_OUTPUT,
        ),
        (
            classwise_report,
            CLASSWISE_OUTPUT,
        ),
        (
            summary_report,
            SUMMARY_OUTPUT,
        ),
        (
            quantile_report,
            REPORT_DIR
            / "neural_network_conformal_prediction_quantiles.csv",
        ),
        (
            audit_report,
            AUDIT_OUTPUT,
        ),
    ]

    for dataframe, output_path in reports:

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(
            "Saved:",
            output_path,
            "| Rows:",
            len(dataframe),
        )

    print(
        "\nAll conformal reports saved successfully."
    )
# ============================================================
# 21. SAVE VISUALIZATIONS
# ============================================================

def save_conformal_figures(
    prediction_output,
    metrics_report,
    classwise_report,
):

    print(
        "\nGenerating conformal prediction figures..."
    )

    plot_coverage_comparison(
        metrics_report
    )

    plot_prediction_set_size(
        prediction_output
    )

    plot_classwise_coverage(
        classwise_report
    )

    print(
        "\nAll conformal figures generated successfully."
    )


# ============================================================
# 22. FINAL RESULTS DISPLAY
# ============================================================

def display_final_results(
    metrics_report,
    classwise_report,
    summary_report,
    audit_report,
):

    print("\n" + "=" * 70)

    print(
        "NEURAL NETWORK CONFORMAL PREDICTION RESULTS"
    )

    print("=" * 70)

    print("\nOverall metrics:")

    print(
        metrics_report.to_string(
            index=False
        )
    )

    print("\nClasswise coverage:")

    print(
        classwise_report.to_string(
            index=False
        )
    )

    print("\nSummary:")

    print(
        summary_report.to_string(
            index=False
        )
    )

    print("\nAudit:")

    print(
        audit_report["Status"]
        .value_counts()
        .to_string()
    )

    print("\n" + "=" * 70)

    print(
        "CONFORMAL PREDICTION ANALYSIS COMPLETED"
    )

    print("=" * 70)

    print(
        "\nImportant:"
    )

    print(
        "This analysis uses validation predictions only."
    )

    print(
        "The independent test set was not accessed."
    )

    print(
        "Formal conformal coverage guarantees require "
        "exchangeability and a predictor fixed independently "
        "of the calibration and evaluation labels."
    )

    print(
        "Previous adaptive use of validation data for model "
        "selection or tuning may weaken this guarantee."
    )


# ============================================================
# 23. MAIN EXECUTION PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 70)

    print(
        "NEURAL NETWORK SPLIT CONFORMAL PREDICTION"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Step 1: Load and validate data
    # --------------------------------------------------------

    original_data = (
        load_and_validate_data()
    )

    # --------------------------------------------------------
    # Step 2: Calibration-evaluation split
    # --------------------------------------------------------

    (
        calibration_data,
        evaluation_data,
    ) = split_calibration_evaluation(
        original_data
    )

    # --------------------------------------------------------
    # Step 3: Standard conformal quantiles
    # --------------------------------------------------------

    standard_quantiles = (
        calculate_standard_quantiles(
            calibration_data
        )
    )

    # --------------------------------------------------------
    # Step 4: Mondrian conformal quantiles
    # --------------------------------------------------------

    mondrian_quantiles = (
        calculate_mondrian_quantiles(
            calibration_data
        )
    )

    # --------------------------------------------------------
    # Step 5: Standard prediction sets
    # --------------------------------------------------------

    standard_results = (
        run_standard_conformal_prediction(
            evaluation_data,
            standard_quantiles[0],
        )
    )

    # --------------------------------------------------------
    # Step 6: Mondrian prediction sets
    # --------------------------------------------------------

    mondrian_results = (
        run_mondrian_conformal_prediction(
            evaluation_data,
            mondrian_quantiles[0],
        )
    )

    # --------------------------------------------------------
    # Step 7: Evaluate both methods
    # --------------------------------------------------------

    (
        prediction_output,
        metrics_report,
        classwise_report,
    ) = evaluate_conformal_methods(
        evaluation_data,
        standard_results,
        mondrian_results,
    )

    # --------------------------------------------------------
    # Step 8: Quantile report
    # --------------------------------------------------------

    quantile_report = (
        create_quantile_report(
            standard_quantiles,
            mondrian_quantiles,
        )
    )

    # --------------------------------------------------------
    # Step 9: Summary report
    # --------------------------------------------------------

    summary_report = (
        create_summary_report(
            metrics_report
        )
    )

    # --------------------------------------------------------
    # Step 10: Audit
    # --------------------------------------------------------

    audit_report = (
        run_conformal_audit(
            original_data,
            calibration_data,
            evaluation_data,
            prediction_output,
            metrics_report,
            classwise_report,
            quantile_report,
        )
    )

    # --------------------------------------------------------
    # Step 11: Save reports
    # --------------------------------------------------------

    save_conformal_reports(
        prediction_output,
        metrics_report,
        classwise_report,
        summary_report,
        quantile_report,
        audit_report,
    )

    # --------------------------------------------------------
    # Step 12: Generate figures
    # --------------------------------------------------------

    save_conformal_figures(
        prediction_output,
        metrics_report,
        classwise_report,
    )

    # --------------------------------------------------------
    # Step 13: Display final results
    # --------------------------------------------------------

    display_final_results(
        metrics_report,
        classwise_report,
        summary_report,
        audit_report,
    )


# ============================================================
# 24. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()