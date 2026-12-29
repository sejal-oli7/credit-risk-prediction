
"""
Neural Network Conformal Prediction
Calibration Sample-Size Sensitivity Analysis

Contribution 51
Home Credit Default Risk Prediction

Studies how calibration sample size affects:
1. Standard split conformal prediction.
2. Mondrian class-conditional conformal prediction.
3. Empirical coverage.
4. Prediction-set efficiency.
5. Classwise coverage.
6. Conformal quantile variability.

Uses validation predictions only.
The independent test set is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]

CLASSES = [0, 1]

COVERAGE_LEVELS = [0.90, 0.95]

CALIBRATION_FRACTIONS = [
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
]

N_REPETITIONS = 30

RANDOM_SEEDS = list(range(42, 72))

INITIAL_RANDOM_STATE = 42

EVALUATION_SIZE = 0.50

ESTABLISHED_THRESHOLD = 0.654183

ROUNDING_TOLERANCE = 0.0000005 + 1e-12

EPSILON = 1e-12

EXPECTED_APPLICANTS = 49202


# ============================================================
# 2. OUTPUT PATHS
# ============================================================

REPLICATES_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_replicates.csv"
)

SUMMARY_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_summary.csv"
)

CLASSWISE_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_classwise.csv"
)

QUANTILES_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_quantiles.csv"
)

CALIBRATION_DESIGN_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_calibration_design.csv"
)

AUDIT_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_audit.csv"
)

COVERAGE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_coverage.png"
)

SET_SIZE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_set_size.png"
)

QUANTILE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_sample_size_sensitivity_quantile_variability.png"
)


# ============================================================
# 3. DIRECTORY CREATION
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 4. DATA LOADING AND VALIDATION
# ============================================================

def load_and_validate_data():

    print("\nLoading validation predictions...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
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
            "Actual_Default must contain only 0 and 1."
        )

    if not data["Predicted_Class"].isin(CLASSES).all():

        raise ValueError(
            "Predicted_Class must contain only 0 and 1."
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
            "Probabilities must be between 0 and 1."
        )

    expected_classes = (
        probabilities >= ESTABLISHED_THRESHOLD
    ).astype(int)

    observed_classes = (
        data["Predicted_Class"].to_numpy(dtype=int)
    )

    mismatches = (
        expected_classes != observed_classes
    )

    distances = np.abs(
        probabilities - ESTABLISHED_THRESHOLD
    )

    unexplained = (
        mismatches
        & (distances > ROUNDING_TOLERANCE)
    )

    if unexplained.any():

        raise ValueError(
            "Prediction threshold consistency failed."
        )

    if len(data) != EXPECTED_APPLICANTS:

        raise ValueError(
            f"Expected {EXPECTED_APPLICANTS} applicants, "
            f"observed {len(data)}."
        )

    if set(data["Actual_Default"].unique()) != set(CLASSES):

        raise ValueError(
            "Both target classes must be present."
        )

    print("Data validation passed.")

    print(
        "Applicants:",
        len(data),
    )

    print(
        "Rounding-related mismatches:",
        int(mismatches.sum()),
    )

    print(
        "Independent test set:",
        "Not used.",
    )

    return data


# ============================================================
# 5. FIXED CALIBRATION AND EVALUATION POOL
# ============================================================

def create_fixed_split(data):

    print("\nCreating fixed calibration and evaluation pools...")

    calibration_pool, evaluation_data = train_test_split(
        data,
        test_size=EVALUATION_SIZE,
        random_state=INITIAL_RANDOM_STATE,
        stratify=data["Actual_Default"],
    )

    calibration_pool = (
        calibration_pool
        .reset_index(drop=True)
    )

    evaluation_data = (
        evaluation_data
        .reset_index(drop=True)
    )

    calibration_ids = set(
        calibration_pool["Applicant_ID"]
    )

    evaluation_ids = set(
        evaluation_data["Applicant_ID"]
    )

    if calibration_ids & evaluation_ids:

        raise ValueError(
            "Calibration and evaluation overlap detected."
        )

    print(
        "Calibration pool:",
        len(calibration_pool),
    )

    print(
        "Fixed evaluation set:",
        len(evaluation_data),
    )

    print(
        "Evaluation default rate:",
        round(
            evaluation_data["Actual_Default"].mean(),
            6,
        ),
    )

    return calibration_pool, evaluation_data


# ============================================================
# 6. NONCONFORMITY SCORES
# ============================================================

def calculate_nonconformity_scores(data):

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

    return 1.0 - true_class_probability


# ============================================================
# 7. FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def calculate_conformal_quantile(
    scores,
    target_coverage,
):

    scores = np.asarray(
        scores,
        dtype=float,
    )

    n = len(scores)

    if n == 0:

        raise ValueError(
            "Calibration scores cannot be empty."
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite calibration scores detected."
        )

    rank = int(
        np.ceil(
            (n + 1) * target_coverage
        )
    )

    sorted_scores = np.sort(scores)

    if rank > n:

        quantile = float("inf")

    else:

        quantile = float(
            sorted_scores[rank - 1]
        )

    return quantile, rank, n


# ============================================================
# 8. CALIBRATION SAMPLE SELECTION
# ============================================================

def select_calibration_sample(
    calibration_pool,
    sample_size,
    random_seed,
):

    if sample_size == len(calibration_pool):

        return calibration_pool.copy().reset_index(drop=True)

    sampled_data, _ = train_test_split(
        calibration_pool,
        train_size=sample_size,
        random_state=random_seed,
        stratify=calibration_pool["Actual_Default"],
    )

    return sampled_data.reset_index(drop=True)


# ============================================================
# 9. CALCULATE STANDARD QUANTILES
# ============================================================

def calculate_standard_quantiles(
    calibration_data,
):

    scores = calculate_nonconformity_scores(
        calibration_data
    )

    results = {}

    records = []

    for coverage in COVERAGE_LEVELS:

        quantile, rank, n = calculate_conformal_quantile(
            scores,
            coverage,
        )

        results[coverage] = quantile

        records.append(
            {
                "Method": "Standard",
                "Target_Coverage": coverage,
                "Class": "All",
                "Calibration_Sample_Size": n,
                "Quantile_Rank": rank,
                "Conformal_Quantile": quantile,
            }
        )

    return results, records


# ============================================================
# 10. CALCULATE MONDRIAN QUANTILES
# ============================================================

def calculate_mondrian_quantiles(
    calibration_data,
):

    scores = calculate_nonconformity_scores(
        calibration_data
    )

    labels = calibration_data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    results = {}

    records = []

    for coverage in COVERAGE_LEVELS:

        results[coverage] = {}

        for class_label in CLASSES:

            class_scores = scores[
                labels == class_label
            ]

            if len(class_scores) == 0:

                raise ValueError(
                    f"No calibration examples for class {class_label}."
                )

            quantile, rank, n = calculate_conformal_quantile(
                class_scores,
                coverage,
            )

            results[coverage][class_label] = quantile

            records.append(
                {
                    "Method": "Mondrian",
                    "Target_Coverage": coverage,
                    "Class": class_label,
                    "Calibration_Sample_Size": n,
                    "Quantile_Rank": rank,
                    "Conformal_Quantile": quantile,
                }
            )

    return results, records


# ============================================================
# 11. CONSTRUCT STANDARD PREDICTION SETS
# ============================================================

def construct_standard_prediction_sets(
    probabilities,
    quantile,
):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    include_0 = (
        probabilities <= quantile + EPSILON
    )

    include_1 = (
        (1.0 - probabilities) <= quantile + EPSILON
    )

    sets = []

    for index in range(len(probabilities)):

        prediction_set = []

        if include_0[index]:

            prediction_set.append(0)

        if include_1[index]:

            prediction_set.append(1)

        sets.append(prediction_set)

    return sets


# ============================================================
# 12. CONSTRUCT MONDRIAN PREDICTION SETS
# ============================================================

def construct_mondrian_prediction_sets(
    probabilities,
    class_quantiles,
):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    quantile_0 = class_quantiles[0]
    quantile_1 = class_quantiles[1]

    include_0 = (
        probabilities <= quantile_0 + EPSILON
    )

    include_1 = (
        (1.0 - probabilities) <= quantile_1 + EPSILON
    )

    sets = []

    for index in range(len(probabilities)):

        prediction_set = []

        if include_0[index]:

            prediction_set.append(0)

        if include_1[index]:

            prediction_set.append(1)

        sets.append(prediction_set)

    return sets


# ============================================================
# 13. PREDICTION SET METRICS
# ============================================================

def calculate_metrics(
    evaluation_data,
    prediction_sets,
):

    labels = evaluation_data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    if len(labels) != len(prediction_sets):

        raise ValueError(
            "Prediction-set length mismatch."
        )

    set_sizes = np.array(
        [
            len(prediction_set)
            for prediction_set in prediction_sets
        ],
        dtype=int,
    )

    covered = np.array(
        [
            labels[index] in prediction_sets[index]
            for index in range(len(labels))
        ],
        dtype=bool,
    )

    metrics = {
        "Empirical_Coverage": float(covered.mean()),
        "Average_Set_Size": float(set_sizes.mean()),
        "Singleton_Rate": float((set_sizes == 1).mean()),
        "Empty_Set_Rate": float((set_sizes == 0).mean()),
        "Full_Set_Rate": float((set_sizes == 2).mean()),
        "Covered_Count": int(covered.sum()),
        "Evaluation_Sample_Size": len(labels),
    }

    classwise_records = []

    for class_label in CLASSES:

        mask = labels == class_label

        classwise_records.append(
            {
                "Class": class_label,
                "Sample_Size": int(mask.sum()),
                "Covered_Count": int(covered[mask].sum()),
                "Empirical_Coverage": float(
                    covered[mask].mean()
                ),
            }
        )

    return metrics, classwise_records


# ============================================================
# 14. RUN ONE CALIBRATION EXPERIMENT
# ============================================================

def run_one_experiment(
    calibration_data,
    evaluation_data,
    fraction,
    repetition,
    seed,
):

    standard_quantiles, standard_records = (
        calculate_standard_quantiles(
            calibration_data
        )
    )

    mondrian_quantiles, mondrian_records = (
        calculate_mondrian_quantiles(
            calibration_data
        )
    )

    probabilities = evaluation_data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    result_records = []

    classwise_records = []

    quantile_records = (
        standard_records
        + mondrian_records
    )

    methods = [
        (
            "Standard",
            standard_quantiles,
        ),
        (
            "Mondrian",
            mondrian_quantiles,
        ),
    ]

    for method_name, quantiles in methods:

        for coverage in COVERAGE_LEVELS:

            if method_name == "Standard":

                prediction_sets = (
                    construct_standard_prediction_sets(
                        probabilities,
                        quantiles[coverage],
                    )
                )

            else:

                prediction_sets = (
                    construct_mondrian_prediction_sets(
                        probabilities,
                        quantiles[coverage],
                    )
                )

            metrics, classwise = calculate_metrics(
                evaluation_data,
                prediction_sets,
            )

            result_records.append(
                {
                    "Calibration_Fraction": fraction,
                    "Calibration_Percentage": fraction * 100,
                    "Calibration_Sample_Size": len(calibration_data),
                    "Repetition": repetition,
                    "Random_Seed": seed,
                    "Method": method_name,
                    "Target_Coverage": coverage,
                    **metrics,
                }
            )

            for record in classwise:

                classwise_records.append(
                    {
                        "Calibration_Fraction": fraction,
                        "Calibration_Percentage": fraction * 100,
                        "Calibration_Sample_Size": len(calibration_data),
                        "Repetition": repetition,
                        "Random_Seed": seed,
                        "Method": method_name,
                        "Target_Coverage": coverage,
                        **record,
                    }
                )

    for record in quantile_records:

        record.update(
            {
                "Calibration_Fraction": fraction,
                "Calibration_Percentage": fraction * 100,
                "Repetition": repetition,
                "Random_Seed": seed,
            }
        )

    return (
        result_records,
        classwise_records,
        quantile_records,
    )


# ============================================================
# 15. RUN ALL EXPERIMENTS
# ============================================================

def run_all_experiments(
    calibration_pool,
    evaluation_data,
):

    print("\nStarting calibration sample-size experiments...")

    all_results = []
    all_classwise = []
    all_quantiles = []
    design_records = []

    total_pool_size = len(calibration_pool)

    for fraction in CALIBRATION_FRACTIONS:

        sample_size = int(
            np.floor(
                total_pool_size * fraction
            )
        )

        print(
            f"\nCalibration fraction: {fraction:.0%}"
        )

        print(
            "Calibration sample size:",
            sample_size,
        )

        for repetition, seed in enumerate(
            RANDOM_SEEDS,
            start=1,
        ):

            calibration_data = select_calibration_sample(
                calibration_pool,
                sample_size,
                seed,
            )

            class_counts = (
                calibration_data["Actual_Default"]
                .value_counts()
                .to_dict()
            )

            design_records.append(
                {
                    "Calibration_Fraction": fraction,
                    "Calibration_Percentage": fraction * 100,
                    "Requested_Sample_Size": sample_size,
                    "Observed_Sample_Size": len(calibration_data),
                    "Repetition": repetition,
                    "Random_Seed": seed,
                    "Class_0_Count": int(class_counts.get(0, 0)),
                    "Class_1_Count": int(class_counts.get(1, 0)),
                }
            )

            results, classwise, quantiles = (
                run_one_experiment(
                    calibration_data,
                    evaluation_data,
                    fraction,
                    repetition,
                    seed,
                )
            )

            all_results.extend(results)
            all_classwise.extend(classwise)
            all_quantiles.extend(quantiles)

        print(
            f"Completed {N_REPETITIONS} repetitions."
        )

    return (
        pd.DataFrame(all_results),
        pd.DataFrame(all_classwise),
        pd.DataFrame(all_quantiles),
        pd.DataFrame(design_records),
    )


# ============================================================
# 16. METRIC SUMMARY
# ============================================================

def create_metric_summary(results):

    metric_columns = [
        "Empirical_Coverage",
        "Average_Set_Size",
        "Singleton_Rate",
        "Empty_Set_Rate",
        "Full_Set_Rate",
    ]

    summary_records = []

    grouping_columns = [
        "Calibration_Fraction",
        "Calibration_Percentage",
        "Calibration_Sample_Size",
        "Method",
        "Target_Coverage",
    ]

    for keys, group in results.groupby(
        grouping_columns,
        sort=True,
    ):

        record = dict(
            zip(grouping_columns, keys)
        )

        record["Repetitions"] = int(
            group["Repetition"].nunique()
        )

        for metric in metric_columns:

            values = group[metric].to_numpy(dtype=float)

            record[f"{metric}_Mean"] = float(
                np.mean(values)
            )

            record[f"{metric}_Std"] = float(
                np.std(values, ddof=0)
            )

            record[f"{metric}_P2_5"] = float(
                np.quantile(values, 0.025)
            )

            record[f"{metric}_P97_5"] = float(
                np.quantile(values, 0.975)
            )

        summary_records.append(record)

    return pd.DataFrame(summary_records)


# ============================================================
# 17. CLASSWISE SUMMARY
# ============================================================

def create_classwise_summary(classwise):

    grouping_columns = [
        "Calibration_Fraction",
        "Calibration_Percentage",
        "Calibration_Sample_Size",
        "Method",
        "Target_Coverage",
        "Class",
    ]

    records = []

    for keys, group in classwise.groupby(
        grouping_columns,
        sort=True,
    ):

        record = dict(
            zip(grouping_columns, keys)
        )

        values = group[
            "Empirical_Coverage"
        ].to_numpy(dtype=float)

        record["Repetitions"] = int(
            group["Repetition"].nunique()
        )

        record["Mean_Coverage"] = float(
            np.mean(values)
        )

        record["Coverage_Std"] = float(
            np.std(values, ddof=0)
        )

        record["Coverage_P2_5"] = float(
            np.quantile(values, 0.025)
        )

        record["Coverage_P97_5"] = float(
            np.quantile(values, 0.975)
        )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 18. QUANTILE SUMMARY
# ============================================================

def create_quantile_summary(quantiles):

    grouping_columns = [
        "Calibration_Fraction",
        "Calibration_Percentage",
        "Method",
        "Target_Coverage",
        "Class",
    ]

    records = []

    for keys, group in quantiles.groupby(
        grouping_columns,
        sort=True,
    ):

        record = dict(
            zip(grouping_columns, keys)
        )

        values = group[
            "Conformal_Quantile"
        ].to_numpy(dtype=float)

        record["Mean_Quantile"] = float(
            np.mean(values)
        )

        record["Quantile_Std"] = float(
            np.std(values, ddof=0)
        )

        record["Quantile_P2_5"] = float(
            np.quantile(values, 0.025)
        )

        record["Quantile_P97_5"] = float(
            np.quantile(values, 0.975)
        )

        record["Mean_Class_Calibration_Size"] = float(
            group["Calibration_Sample_Size"].mean()
        )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 19. AUDIT
# ============================================================

def run_audit(
    original_data,
    calibration_pool,
    evaluation_data,
    results,
    classwise,
    quantiles,
    design,
):

    print("\nRunning sample-size sensitivity audit...")

    audit_records = []

    def check(name, condition, details):

        audit_records.append(
            {
                "Check": name,
                "Status": "PASS" if condition else "FAIL",
                "Details": details,
            }
        )

        print(
            f"{'PASS' if condition else 'FAIL'}: {name}"
        )

    check(
        "Expected original applicant count",
        len(original_data) == EXPECTED_APPLICANTS,
        f"Observed={len(original_data)}",
    )

    check(
        "Unique original applicant IDs",
        original_data["Applicant_ID"].is_unique,
        "Original applicant IDs are unique.",
    )

    check(
        "Complete fixed split",
        (
            len(calibration_pool) + len(evaluation_data)
            == len(original_data)
        ),
        (
            f"Calibration pool={len(calibration_pool)}, "
            f"Evaluation={len(evaluation_data)}"
        ),
    )

    overlap = (
        set(calibration_pool["Applicant_ID"])
        & set(evaluation_data["Applicant_ID"])
    )

    check(
        "No calibration-evaluation overlap",
        len(overlap) == 0,
        f"Overlap={len(overlap)}",
    )

    check(
        "Both classes in calibration pool",
        set(calibration_pool["Actual_Default"].unique())
        == set(CLASSES),
        "Both classes are present.",
    )

    check(
        "Both classes in evaluation set",
        set(evaluation_data["Actual_Default"].unique())
        == set(CLASSES),
        "Both classes are present.",
    )

    expected_repetitions = (
        len(CALIBRATION_FRACTIONS)
        * N_REPETITIONS
    )

    check(
        "Expected calibration design rows",
        len(design) == expected_repetitions,
        f"Expected={expected_repetitions}, Observed={len(design)}",
    )

    expected_result_rows = (
        expected_repetitions
        * len(COVERAGE_LEVELS)
        * 2
    )

    check(
        "Expected metric result rows",
        len(results) == expected_result_rows,
        f"Expected={expected_result_rows}, Observed={len(results)}",
    )

    expected_classwise_rows = (
        expected_result_rows * len(CLASSES)
    )

    check(
        "Expected classwise result rows",
        len(classwise) == expected_classwise_rows,
        f"Expected={expected_classwise_rows}, Observed={len(classwise)}",
    )

    expected_quantile_rows = (
        expected_repetitions
        * len(COVERAGE_LEVELS)
        * (1 + len(CLASSES))
    )

    check(
        "Expected quantile result rows",
        len(quantiles) == expected_quantile_rows,
        f"Expected={expected_quantile_rows}, Observed={len(quantiles)}",
    )

    check(
        "Fixed evaluation sample size",
        results["Evaluation_Sample_Size"].nunique() == 1
        and results["Evaluation_Sample_Size"].iloc[0]
        == len(evaluation_data),
        "Every experiment uses the same evaluation set.",
    )

    check(
        "All calibration sample sizes correct",
        bool(
            (
                design["Requested_Sample_Size"]
                == design["Observed_Sample_Size"]
            ).all()
        ),
        "Requested and observed sample sizes match.",
    )

    check(
        "All experiments contain both calibration classes",
        bool(
            (
                (design["Class_0_Count"] > 0)
                & (design["Class_1_Count"] > 0)
            ).all()
        ),
        "Every calibration sample contains both classes.",
    )

    check(
        "Unique repetitions per calibration fraction",
        bool(
            (
                design.groupby("Calibration_Fraction")[
                    "Repetition"
                ].nunique()
                == N_REPETITIONS
            ).all()
        ),
        "All calibration fractions contain 30 repetitions.",
    )

    check(
        "Finite conformal quantiles",
        bool(
            np.isfinite(
                quantiles["Conformal_Quantile"].to_numpy(dtype=float)
            ).all()
        ),
        "All conformal quantiles are finite.",
    )

    check(
        "Valid empirical coverage",
        bool(
            results["Empirical_Coverage"].between(0, 1).all()
        ),
        "All empirical coverage values are between 0 and 1.",
    )

    check(
        "Valid prediction-set sizes",
        bool(
            results["Average_Set_Size"].between(0, 2).all()
        ),
        "Average set sizes are between 0 and 2.",
    )

    check(
        "No independent test-set input",
        INPUT_FILE.name
        == "neural_network_individual_predictions.csv",
        "Only validation prediction CSV is used.",
    )

    audit_report = pd.DataFrame(audit_records)

    return audit_report


# ============================================================
# 20. COVERAGE FIGURE
# ============================================================

def plot_coverage(summary):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    for index, coverage in enumerate(COVERAGE_LEVELS):

        ax = axes[index]

        subset = summary[
            summary["Target_Coverage"] == coverage
        ]

        for method in ["Standard", "Mondrian"]:

            method_data = subset[
                subset["Method"] == method
            ].sort_values("Calibration_Percentage")

            x = method_data[
                "Calibration_Percentage"
            ].to_numpy(dtype=float)

            mean = method_data[
                "Empirical_Coverage_Mean"
            ].to_numpy(dtype=float)

            lower = method_data[
                "Empirical_Coverage_P2_5"
            ].to_numpy(dtype=float)

            upper = method_data[
                "Empirical_Coverage_P97_5"
            ].to_numpy(dtype=float)

            ax.plot(
                x,
                mean,
                marker="o",
                label=method,
            )

            ax.fill_between(
                x,
                lower,
                upper,
                alpha=0.15,
            )

        ax.axhline(
            coverage,
            linestyle="--",
            label="Target Coverage",
        )

        ax.set_title(
            f"Target Coverage: {coverage:.0%}"
        )

        ax.set_xlabel(
            "Calibration Sample (%)"
        )

        ax.set_ylabel(
            "Empirical Coverage"
        )

        ax.set_ylim(0, 1.05)

        ax.grid(
            alpha=0.3
        )

        ax.legend()

    fig.suptitle(
        "Calibration Sample Size vs Empirical Coverage"
    )

    fig.tight_layout()

    fig.savefig(
        COVERAGE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", COVERAGE_FIGURE)


# ============================================================
# 21. SET SIZE FIGURE
# ============================================================

def plot_set_size(summary):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    for index, coverage in enumerate(COVERAGE_LEVELS):

        ax = axes[index]

        subset = summary[
            summary["Target_Coverage"] == coverage
        ]

        for method in ["Standard", "Mondrian"]:

            method_data = subset[
                subset["Method"] == method
            ].sort_values("Calibration_Percentage")

            ax.plot(
                method_data["Calibration_Percentage"],
                method_data["Average_Set_Size_Mean"],
                marker="o",
                label=method,
            )

        ax.set_title(
            f"Target Coverage: {coverage:.0%}"
        )

        ax.set_xlabel(
            "Calibration Sample (%)"
        )

        ax.set_ylabel(
            "Average Prediction-Set Size"
        )

        ax.set_ylim(0, 2.05)

        ax.grid(
            alpha=0.3
        )

        ax.legend()

    fig.suptitle(
        "Calibration Sample Size vs Prediction-Set Efficiency"
    )

    fig.tight_layout()

    fig.savefig(
        SET_SIZE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", SET_SIZE_FIGURE)


# ============================================================
# 22. QUANTILE VARIABILITY FIGURE
# ============================================================

def plot_quantile_variability(quantile_summary):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    for index, coverage in enumerate(COVERAGE_LEVELS):

        ax = axes[index]

        subset = quantile_summary[
            quantile_summary["Target_Coverage"] == coverage
        ]

        for method in ["Standard", "Mondrian"]:

            method_data = subset[
                subset["Method"] == method
            ]

            classes = (
                ["All"]
                if method == "Standard"
                else [0, 1]
            )

            for class_label in classes:

                class_data = method_data[
                    method_data["Class"] == class_label
                ].sort_values("Calibration_Percentage")

                label = (
                    method
                    if method == "Standard"
                    else f"Mondrian class {class_label}"
                )

                ax.plot(
                    class_data["Calibration_Percentage"],
                    class_data["Quantile_Std"],
                    marker="o",
                    label=label,
                )

        ax.set_title(
            f"Target Coverage: {coverage:.0%}"
        )

        ax.set_xlabel(
            "Calibration Sample (%)"
        )

        ax.set_ylabel(
            "Standard Deviation of Quantile"
        )

        ax.grid(
            alpha=0.3
        )

        ax.legend()

    fig.suptitle(
        "Calibration Sample Size vs Quantile Variability"
    )

    fig.tight_layout()

    fig.savefig(
        QUANTILE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", QUANTILE_FIGURE)


# ============================================================
# 23. SAVE REPORTS
# ============================================================

def save_reports(
    results,
    summary,
    classwise,
    quantiles,
    design,
    audit,
):

    results.to_csv(
        REPLICATES_OUTPUT,
        index=False,
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    classwise.to_csv(
        CLASSWISE_OUTPUT,
        index=False,
    )

    quantiles.to_csv(
        QUANTILES_OUTPUT,
        index=False,
    )

    design.to_csv(
        CALIBRATION_DESIGN_OUTPUT,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    print("\nSaved all CSV reports.")


# ============================================================
# 24. FINAL RESULTS
# ============================================================

def display_results(
    summary,
    audit,
):

    print("\n" + "=" * 75)

    print(
        "CALIBRATION SAMPLE-SIZE SENSITIVITY RESULTS"
    )

    print("=" * 75)

    columns = [
        "Calibration_Percentage",
        "Method",
        "Target_Coverage",
        "Empirical_Coverage_Mean",
        "Empirical_Coverage_Std",
        "Average_Set_Size_Mean",
        "Singleton_Rate_Mean",
    ]

    print(
        summary[columns]
        .round(5)
        .to_string(index=False)
    )

    print("\nAudit results:")

    print(
        audit["Status"]
        .value_counts()
        .to_string()
    )

    print(
        "\nTotal audit checks:",
        len(audit),
    )

    print(
        "Passed:",
        int((audit["Status"] == "PASS").sum()),
    )

    print(
        "Failed:",
        int((audit["Status"] == "FAIL").sum()),
    )

    print("\nImportant limitations:")

    print(
        "Repeated subsamples overlap and are not independent replicates."
    )

    print(
        "Percentile ranges describe observed subsampling variability, "
        "not formal confidence intervals."
    )

    print(
        "The 100% calibration sample is identical across repetitions."
    )

    print(
        "The evaluation set remains fixed across all experiments."
    )

    print(
        "Only validation predictions are used."
    )

    print(
        "The independent test set was not accessed."
    )

    print(
        "Formal conformal guarantees require exchangeability and "
        "a predictor fixed independently of calibration and "
        "evaluation labels."
    )

    print(
        "Previous adaptive validation use may weaken formal guarantees."
    )


# ============================================================
# 25. MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 75)

    print(
        "NEURAL NETWORK CONFORMAL CALIBRATION SAMPLE-SIZE SENSITIVITY"
    )

    print("=" * 75)

    print(
        "Calibration fractions:",
        CALIBRATION_FRACTIONS,
    )

    print(
        "Repetitions per fraction:",
        N_REPETITIONS,
    )

    print(
        "Target coverage levels:",
        COVERAGE_LEVELS,
    )

    print(
        "Independent test set:",
        "Not used.",
    )

    # Step 1: Load validation predictions

    original_data = load_and_validate_data()

    # Step 2: Create one fixed split

    calibration_pool, evaluation_data = create_fixed_split(
        original_data
    )

    # Step 3: Run all sample-size experiments

    (
        results,
        classwise,
        quantiles,
        design,
    ) = run_all_experiments(
        calibration_pool,
        evaluation_data,
    )

    # Step 4: Create summaries

    summary = create_metric_summary(
        results
    )

    classwise_summary = create_classwise_summary(
        classwise
    )

    quantile_summary = create_quantile_summary(
        quantiles
    )

    # Step 5: Run audit

    audit = run_audit(
        original_data,
        calibration_pool,
        evaluation_data,
        results,
        classwise,
        quantiles,
        design,
    )

    if (audit["Status"] == "FAIL").any():

        raise RuntimeError(
            "One or more audit checks failed. "
            "Review the audit report."
        )

    # Step 6: Save reports

    save_reports(
        results,
        summary,
        classwise_summary,
        quantile_summary,
        design,
        audit,
    )

    # Step 7: Generate figures

    plot_coverage(summary)

    plot_set_size(summary)

    plot_quantile_variability(
        quantile_summary
    )

    # Step 8: Display final results

    display_results(
        summary,
        audit,
    )

    print("\n" + "=" * 75)

    print(
        "CALIBRATION SAMPLE-SIZE SENSITIVITY ANALYSIS COMPLETED"
    )

    print("=" * 75)


# ============================================================
# 26. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
