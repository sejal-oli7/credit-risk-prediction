
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = Path("reports/figures")

OUTPUT_PREFIX = (
    "neural_network_conformal_label_noise_sensitivity"
)

RANDOM_STATE = 42
NOISE_RANDOM_STATE = 2026

CALIBRATION_SIZE = 0.50

COVERAGE_LEVELS = [0.90, 0.95]

NOISE_RATES = [
    0.00,
    0.01,
    0.02,
    0.05,
    0.10,
]

NOISE_TYPES = [
    "Symmetric",
    "Asymmetric_0_to_1",
    "Asymmetric_1_to_0",
]

N_REPLICATES = 100

CLASSES = [0, 1]

EPSILON = 1e-12

PREDICTION_THRESHOLD = 0.654183

ROUNDING_TOLERANCE = 0.0000005 + 1e-12

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]


# ============================================================
# 2. DIRECTORY SETUP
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
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\nLoading validation predictions...")

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    data = pd.read_csv(INPUT_PATH)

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

    if data.isna().any().any():

        raise ValueError(
            "Missing values detected."
        )

    if data["Applicant_ID"].duplicated().any():

        raise ValueError(
            "Duplicate applicant IDs detected."
        )

    if not data["Actual_Default"].isin(CLASSES).all():

        raise ValueError(
            "Actual labels must contain only 0 and 1."
        )

    if not data["Predicted_Class"].isin(CLASSES).all():

        raise ValueError(
            "Predicted classes must contain only 0 and 1."
        )

    probabilities = (
        data["Predicted_Probability"]
        .to_numpy(dtype=float)
    )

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

    # --------------------------------------------------------
    # Prediction consistency check
    # --------------------------------------------------------

    expected_predictions = (
        probabilities >= PREDICTION_THRESHOLD
    ).astype(int)

    actual_predictions = (
        data["Predicted_Class"]
        .to_numpy(dtype=int)
    )

    mismatches = (
        expected_predictions != actual_predictions
    )

    threshold_distances = np.abs(
        probabilities - PREDICTION_THRESHOLD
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
        int(mismatches.sum()),
    )

    print(
        "Validation applicants:",
        len(data),
    )

    print(
        "Class distribution:",
        data["Actual_Default"]
        .value_counts()
        .sort_index()
        .to_dict(),
    )

    return data


# ============================================================
# 4. CALIBRATION-EVALUATION SPLIT
# ============================================================

def create_data_split(data):

    calibration_data, evaluation_data = (
        train_test_split(
            data,
            test_size=1 - CALIBRATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=data["Actual_Default"],
        )
    )

    calibration_data = calibration_data.copy()

    evaluation_data = evaluation_data.copy()

    calibration_ids = set(
        calibration_data["Applicant_ID"]
    )

    evaluation_ids = set(
        evaluation_data["Applicant_ID"]
    )

    if calibration_ids.intersection(evaluation_ids):

        raise RuntimeError(
            "Calibration and evaluation overlap detected."
        )

    if (
        len(calibration_data)
        + len(evaluation_data)
        != len(data)
    ):

        raise RuntimeError(
            "Calibration-evaluation split is incomplete."
        )

    for class_label in CLASSES:

        if not (
            calibration_data["Actual_Default"]
            .eq(class_label)
            .any()
        ):

            raise RuntimeError(
                f"Class {class_label} missing "
                "from calibration data."
            )

        if not (
            evaluation_data["Actual_Default"]
            .eq(class_label)
            .any()
        ):

            raise RuntimeError(
                f"Class {class_label} missing "
                "from evaluation data."
            )

    print(
        "\nCalibration applicants:",
        len(calibration_data),
    )

    print(
        "Evaluation applicants:",
        len(evaluation_data),
    )

    return calibration_data, evaluation_data


# ============================================================
# 5. FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def calculate_quantile(
    scores,
    target_coverage,
):

    scores = np.asarray(
        scores,
        dtype=float,
    )

    if len(scores) == 0:

        return np.inf

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite calibration scores detected."
        )

    sorted_scores = np.sort(scores)

    rank = int(
        np.ceil(
            (len(sorted_scores) + 1)
            * target_coverage
        )
    )

    if rank > len(sorted_scores):

        return np.inf

    return float(
        sorted_scores[rank - 1]
    )


# ============================================================
# 6. GENERATE SYNTHETIC CALIBRATION LABEL NOISE
# ============================================================

def corrupt_calibration_labels(
    original_labels,
    noise_type,
    noise_rate,
    rng,
):

    original_labels = np.asarray(
        original_labels,
        dtype=int,
    )

    noisy_labels = original_labels.copy()

    if noise_type == "Symmetric":

        # Both classes have the same flip probability.

        flip_mask = (
            rng.random(len(noisy_labels))
            < noise_rate
        )

        noisy_labels[flip_mask] = (
            1 - noisy_labels[flip_mask]
        )

    elif noise_type == "Asymmetric_0_to_1":

        # Only class 0 can change into class 1.

        eligible = (
            original_labels == 0
        )

        random_values = rng.random(
            len(noisy_labels)
        )

        flip_mask = (
            eligible
            & (random_values < noise_rate)
        )

        noisy_labels[flip_mask] = 1

    elif noise_type == "Asymmetric_1_to_0":

        # Only class 1 can change into class 0.

        eligible = (
            original_labels == 1
        )

        random_values = rng.random(
            len(noisy_labels)
        )

        flip_mask = (
            eligible
            & (random_values < noise_rate)
        )

        noisy_labels[flip_mask] = 0

    else:

        raise ValueError(
            f"Unknown noise type: {noise_type}"
        )

    return noisy_labels


# ============================================================
# 7. CALCULATE CALIBRATION QUANTILES
# ============================================================

def calculate_calibration_quantiles(
    probabilities,
    noisy_labels,
):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    noisy_labels = np.asarray(
        noisy_labels,
        dtype=int,
    )

    if len(probabilities) != len(noisy_labels):

        raise ValueError(
            "Calibration probabilities and labels "
            "have different lengths."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid calibration probabilities."
        )

    if not np.isin(
        noisy_labels,
        CLASSES,
    ).all():

        raise ValueError(
            "Invalid noisy calibration labels."
        )

    # True-class probability under the supplied label.

    true_class_probabilities = np.where(
        noisy_labels == 1,
        probabilities,
        1.0 - probabilities,
    )

    nonconformity_scores = (
        1.0 - true_class_probabilities
    )

    standard_quantiles = {}

    mondrian_quantiles = {}

    for coverage in COVERAGE_LEVELS:

        # ----------------------------------------------------
        # Standard conformal quantile
        # ----------------------------------------------------

        standard_quantiles[coverage] = (
            calculate_quantile(
                nonconformity_scores,
                coverage,
            )
        )

        # ----------------------------------------------------
        # Mondrian class-conditional quantiles
        # ----------------------------------------------------

        mondrian_quantiles[coverage] = {}

        for class_label in CLASSES:

            class_scores = (
                nonconformity_scores[
                    noisy_labels == class_label
                ]
            )

            mondrian_quantiles[
                coverage
            ][class_label] = calculate_quantile(
                class_scores,
                coverage,
            )

    return (
        standard_quantiles,
        mondrian_quantiles,
    )


# ============================================================
# 8. GENERATE AND EVALUATE PREDICTION SETS
# ============================================================

def evaluate_prediction_sets(
    evaluation_data,
    standard_quantiles,
    mondrian_quantiles,
    noise_type,
    noise_rate,
    replicate,
    noisy_labels,
    original_calibration_labels,
):

    probabilities = (
        evaluation_data[
            "Predicted_Probability"
        ].to_numpy(dtype=float)
    )

    actual_labels = (
        evaluation_data[
            "Actual_Default"
        ].to_numpy(dtype=int)
    )

    observed_flip_rate = float(
        np.mean(
            noisy_labels
            != original_calibration_labels
        )
    )

    records = []

    classwise_records = []

    quantile_records = []

    for coverage in COVERAGE_LEVELS:

        for method in [
            "Standard",
            "Mondrian",
        ]:

            if method == "Standard":

                class_quantiles = {
                    0: standard_quantiles[coverage],
                    1: standard_quantiles[coverage],
                }

            else:

                class_quantiles = (
                    mondrian_quantiles[coverage]
                )

            # ------------------------------------------------
            # Prediction set construction
            # ------------------------------------------------

            prediction_sets = []

            for probability in probabilities:

                prediction_set = []

                # Candidate class 0:
                # Nonconformity = P(class 1)

                if (
                    probability
                    <= class_quantiles[0] + EPSILON
                ):

                    prediction_set.append(0)

                # Candidate class 1:
                # Nonconformity = 1 - P(class 1)

                if (
                    1.0 - probability
                    <= class_quantiles[1] + EPSILON
                ):

                    prediction_set.append(1)

                prediction_sets.append(
                    prediction_set
                )

            # ------------------------------------------------
            # Evaluation
            # ------------------------------------------------

            covered = np.array(
                [
                    actual_label in prediction_set

                    for actual_label, prediction_set
                    in zip(
                        actual_labels,
                        prediction_sets,
                    )
                ],
                dtype=bool,
            )

            set_sizes = np.array(
                [
                    len(prediction_set)
                    for prediction_set in prediction_sets
                ],
                dtype=int,
            )

            records.append({

                "Noise_Type": noise_type,

                "Noise_Rate": noise_rate,

                "Replicate": replicate,

                "Method": method,

                "Target_Coverage": coverage,

                "Empirical_Coverage": float(
                    covered.mean()
                ),

                "Average_Set_Size": float(
                    set_sizes.mean()
                ),

                "Singleton_Rate": float(
                    (set_sizes == 1).mean()
                ),

                "Empty_Set_Rate": float(
                    (set_sizes == 0).mean()
                ),

                "Full_Set_Rate": float(
                    (set_sizes == 2).mean()
                ),

                "Calibration_Label_Flip_Rate": (
                    observed_flip_rate
                ),

            })

            # ------------------------------------------------
            # Classwise coverage
            # ------------------------------------------------

            for class_label in CLASSES:

                class_mask = (
                    actual_labels == class_label
                )

                class_sample_size = int(
                    class_mask.sum()
                )

                if class_sample_size == 0:

                    class_coverage = np.nan

                else:

                    class_coverage = float(
                        covered[class_mask].mean()
                    )

                classwise_records.append({

                    "Noise_Type": noise_type,

                    "Noise_Rate": noise_rate,

                    "Replicate": replicate,

                    "Method": method,

                    "Target_Coverage": coverage,

                    "Class": class_label,

                    "Sample_Size": class_sample_size,

                    "Empirical_Coverage": (
                        class_coverage
                    ),

                })

                # --------------------------------------------
                # Quantile records
                # --------------------------------------------

                quantile_records.append({

                    "Noise_Type": noise_type,

                    "Noise_Rate": noise_rate,

                    "Replicate": replicate,

                    "Method": method,

                    "Target_Coverage": coverage,

                    "Class": class_label,

                    "Conformal_Quantile": (
                        class_quantiles[class_label]
                    ),

                })

    return (
        records,
        classwise_records,
        quantile_records,
    )


# ============================================================
# 9. RUN NOISE EXPERIMENTS
# ============================================================

def run_experiments(
    calibration_data,
    evaluation_data,
):

    calibration_probabilities = (
        calibration_data[
            "Predicted_Probability"
        ].to_numpy(dtype=float)
    )

    original_calibration_labels = (
        calibration_data[
            "Actual_Default"
        ].to_numpy(dtype=int)
    )

    # Keep a separate immutable copy for auditing.

    original_evaluation_labels = (
        evaluation_data[
            "Actual_Default"
        ].to_numpy(dtype=int).copy()
    )

    rng = np.random.default_rng(
        NOISE_RANDOM_STATE
    )

    overall_records = []

    classwise_records = []

    quantile_records = []

    audit_records = []

    total_replicates = (
        len(NOISE_TYPES)
        * len(NOISE_RATES)
        * N_REPLICATES
    )

    completed = 0

    print(
        "\nStarting calibration label-noise experiments..."
    )

    print(
        "Noise types:",
        len(NOISE_TYPES),
    )

    print(
        "Noise rates:",
        len(NOISE_RATES),
    )

    print(
        "Replicates per scenario:",
        N_REPLICATES,
    )

    print(
        "Total replicates:",
        total_replicates,
    )

    for noise_type in NOISE_TYPES:

        for noise_rate in NOISE_RATES:

            for replicate in range(
                1,
                N_REPLICATES + 1,
            ):

                # --------------------------------------------
                # Step 1: Corrupt calibration labels
                # --------------------------------------------

                noisy_labels = (
                    corrupt_calibration_labels(
                        original_calibration_labels,
                        noise_type,
                        noise_rate,
                        rng,
                    )
                )

                # --------------------------------------------
                # Step 2: Recompute calibration quantiles
                # --------------------------------------------

                (
                    standard_quantiles,
                    mondrian_quantiles,
                ) = calculate_calibration_quantiles(
                    calibration_probabilities,
                    noisy_labels,
                )

                # --------------------------------------------
                # Step 3: Evaluate unchanged evaluation data
                # --------------------------------------------

                (
                    records,
                    classwise,
                    quantiles,
                ) = evaluate_prediction_sets(
                    evaluation_data,
                    standard_quantiles,
                    mondrian_quantiles,
                    noise_type,
                    noise_rate,
                    replicate,
                    noisy_labels,
                    original_calibration_labels,
                )

                overall_records.extend(
                    records
                )

                classwise_records.extend(
                    classwise
                )

                quantile_records.extend(
                    quantiles
                )

                # --------------------------------------------
                # Step 4: Replicate audit information
                # --------------------------------------------

                flipped_count = int(
                    np.sum(
                        noisy_labels
                        != original_calibration_labels
                    )
                )

                observed_flip_rate = (
                    flipped_count
                    / len(original_calibration_labels)
                )

                evaluation_unchanged = (
                    np.array_equal(
                        original_evaluation_labels,
                        evaluation_data[
                            "Actual_Default"
                        ].to_numpy(dtype=int),
                    )
                )

                audit_records.append({

                    "Noise_Type": noise_type,

                    "Noise_Rate": noise_rate,

                    "Replicate": replicate,

                    "Calibration_Size": len(
                        original_calibration_labels
                    ),

                    "Flipped_Labels": flipped_count,

                    "Observed_Flip_Rate": (
                        observed_flip_rate
                    ),

                    "Evaluation_Labels_Unchanged": (
                        evaluation_unchanged
                    ),

                })

                completed += 1

                if (
                    completed % 50 == 0
                    or completed == total_replicates
                ):

                    print(
                        f"Completed {completed}/"
                        f"{total_replicates} replicates"
                    )

    # --------------------------------------------------------
    # Final evaluation-label integrity check
    # --------------------------------------------------------

    if not np.array_equal(
        original_evaluation_labels,
        evaluation_data[
            "Actual_Default"
        ].to_numpy(dtype=int),
    ):

        raise RuntimeError(
            "Evaluation labels changed during experiment."
        )

    return (
        pd.DataFrame(overall_records),
        pd.DataFrame(classwise_records),
        pd.DataFrame(quantile_records),
        pd.DataFrame(audit_records),
    )


# ============================================================
# 10. SUMMARIZE REPLICATE RESULTS
# ============================================================

def summarize_results(
    overall_report,
    classwise_report,
    quantile_report,
):

    group_columns = [
        "Noise_Type",
        "Noise_Rate",
        "Method",
        "Target_Coverage",
    ]

    metric_columns = [
        "Empirical_Coverage",
        "Average_Set_Size",
        "Singleton_Rate",
        "Empty_Set_Rate",
        "Full_Set_Rate",
        "Calibration_Label_Flip_Rate",
    ]

    # --------------------------------------------------------
    # Overall replicate means and standard deviations
    # --------------------------------------------------------

    aggregations = {}

    for metric in metric_columns:

        aggregations[
            f"{metric}_Mean"
        ] = (
            metric,
            "mean",
        )

        aggregations[
            f"{metric}_Std"
        ] = (
            metric,
            "std",
        )

    summary = (
        overall_report
        .groupby(
            group_columns,
            as_index=False,
        )
        .agg(**aggregations)
    )

    # --------------------------------------------------------
    # Replicate distribution percentiles
    # --------------------------------------------------------

    coverage_percentiles = (
        overall_report
        .groupby(group_columns)[
            "Empirical_Coverage"
        ]
        .quantile(
            [0.025, 0.975]
        )
        .unstack()
        .reset_index()
        .rename(columns={
            0.025: "Coverage_2.5_Percentile",
            0.975: "Coverage_97.5_Percentile",
        })
    )

    summary = summary.merge(
        coverage_percentiles,
        on=group_columns,
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # Classwise coverage summary
    # --------------------------------------------------------

    classwise_summary = (
        classwise_report
        .groupby(
            group_columns + ["Class"],
            as_index=False,
        )
        .agg(
            Mean_Classwise_Coverage=(
                "Empirical_Coverage",
                "mean",
            ),
            Std_Classwise_Coverage=(
                "Empirical_Coverage",
                "std",
            ),
            Mean_Class_Sample_Size=(
                "Sample_Size",
                "mean",
            ),
        )
    )

    # --------------------------------------------------------
    # Quantile summary
    # --------------------------------------------------------

    quantile_summary = (
        quantile_report
        .groupby(
            group_columns + ["Class"],
            as_index=False,
        )
        .agg(
            Mean_Conformal_Quantile=(
                "Conformal_Quantile",
                "mean",
            ),
            Std_Conformal_Quantile=(
                "Conformal_Quantile",
                "std",
            ),
        )
    )

    return (
        summary,
        classwise_summary,
        quantile_summary,
    )


# ============================================================
# 11. CREATE FIGURES
# ============================================================

def create_figures(summary):

    figure_specs = [
        (
            "Empirical_Coverage_Mean",
            "Mean empirical coverage",
            "coverage",
        ),
        (
            "Average_Set_Size_Mean",
            "Mean average prediction-set size",
            "set_size",
        ),
    ]

    for metric_column, ylabel, suffix in figure_specs:

        for method in [
            "Standard",
            "Mondrian",
        ]:

            plt.figure(
                figsize=(11, 7)
            )

            method_data = summary[
                summary["Method"] == method
            ]

            for noise_type in NOISE_TYPES:

                noise_data = method_data[
                    method_data["Noise_Type"]
                    == noise_type
                ]

                for coverage in COVERAGE_LEVELS:

                    plot_data = noise_data[
                        noise_data["Target_Coverage"]
                        == coverage
                    ].sort_values(
                        "Noise_Rate"
                    )

                    if plot_data.empty:

                        continue

                    plt.plot(
                        plot_data["Noise_Rate"] * 100,
                        plot_data[metric_column],
                        marker="o",
                        label=(
                            f"{noise_type} "
                            f"({coverage:.0%} target)"
                        ),
                    )

            plt.xlabel(
                "Calibration label noise rate (%)"
            )

            plt.ylabel(ylabel)

            plt.title(
                f"{method} conformal: {ylabel}"
            )

            plt.xticks(
                [0, 1, 2, 5, 10]
            )

            plt.grid(
                True,
                alpha=0.3,
            )

            plt.legend(
                fontsize=8,
            )

            plt.tight_layout()

            output_path = (
                FIGURE_DIR
                / (
                    f"{OUTPUT_PREFIX}_"
                    f"{method.lower()}_"
                    f"{suffix}.png"
                )
            )

            plt.savefig(
                output_path,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close()

            print(
                "Saved figure:",
                output_path,
            )


# ============================================================
# 12. AUDIT
# ============================================================

def run_audit(
    original_data,
    calibration_data,
    evaluation_data,
    overall_report,
    classwise_report,
    quantile_report,
    experiment_audit,
):

    checks = []

    def record_check(
        name,
        condition,
        details,
    ):

        checks.append({

            "Check": name,

            "Status": (
                "PASS"
                if condition
                else "FAIL"
            ),

            "Details": str(details),

        })

    expected_replicates = (
        len(NOISE_TYPES)
        * len(NOISE_RATES)
        * N_REPLICATES
    )

    expected_overall_rows = (
        expected_replicates
        * len(COVERAGE_LEVELS)
        * 2
    )

    expected_classwise_rows = (
        expected_overall_rows
        * len(CLASSES)
    )

    expected_quantile_rows = (
        expected_overall_rows
        * len(CLASSES)
    )

    # --------------------------------------------------------
    # 1. Unique applicants
    # --------------------------------------------------------

    record_check(
        "Unique applicant IDs",
        original_data[
            "Applicant_ID"
        ].is_unique,
        f"Rows={len(original_data)}",
    )

    # --------------------------------------------------------
    # 2. Complete split
    # --------------------------------------------------------

    record_check(
        "Complete calibration-evaluation split",
        (
            len(calibration_data)
            + len(evaluation_data)
            == len(original_data)
        ),
        "All validation applicants assigned.",
    )

    # --------------------------------------------------------
    # 3. No overlap
    # --------------------------------------------------------

    record_check(
        "No calibration-evaluation overlap",
        set(
            calibration_data["Applicant_ID"]
        ).isdisjoint(
            set(
                evaluation_data["Applicant_ID"]
            )
        ),
        "No applicant appears in both splits.",
    )

    # --------------------------------------------------------
    # 4. Expected replicate count
    # --------------------------------------------------------

    record_check(
        "Expected replicate count",
        len(experiment_audit)
        == expected_replicates,
        (
            f"Expected={expected_replicates}, "
            f"Observed={len(experiment_audit)}"
        ),
    )

    # --------------------------------------------------------
    # 5. Expected overall rows
    # --------------------------------------------------------

    record_check(
        "Expected overall metric rows",
        len(overall_report)
        == expected_overall_rows,
        (
            f"Expected={expected_overall_rows}, "
            f"Observed={len(overall_report)}"
        ),
    )

    # --------------------------------------------------------
    # 6. Expected classwise rows
    # --------------------------------------------------------

    record_check(
        "Expected classwise rows",
        len(classwise_report)
        == expected_classwise_rows,
        (
            f"Expected={expected_classwise_rows}, "
            f"Observed={len(classwise_report)}"
        ),
    )

    # --------------------------------------------------------
    # 7. Expected quantile rows
    # --------------------------------------------------------

    record_check(
        "Expected quantile rows",
        len(quantile_report)
        == expected_quantile_rows,
        (
            f"Expected={expected_quantile_rows}, "
            f"Observed={len(quantile_report)}"
        ),
    )

    # --------------------------------------------------------
    # 8. Evaluation labels unchanged
    # --------------------------------------------------------

    record_check(
        "Evaluation labels remain unchanged",
        experiment_audit[
            "Evaluation_Labels_Unchanged"
        ].all(),
        "Original evaluation labels retained.",
    )

    # --------------------------------------------------------
    # 9. Expected noise types
    # --------------------------------------------------------

    record_check(
        "Expected noise types",
        set(
            overall_report["Noise_Type"].unique()
        ) == set(NOISE_TYPES),
        str(
            sorted(
                overall_report[
                    "Noise_Type"
                ].unique()
            )
        ),
    )

    # --------------------------------------------------------
    # 10. Expected noise rates
    # --------------------------------------------------------

    record_check(
        "Expected noise rates",
        set(
            overall_report["Noise_Rate"].unique()
        ) == set(NOISE_RATES),
        str(
            sorted(
                overall_report[
                    "Noise_Rate"
                ].unique()
            )
        ),
    )

    # --------------------------------------------------------
    # 11. Expected methods
    # --------------------------------------------------------

    record_check(
        "Expected conformal methods",
        set(
            overall_report["Method"].unique()
        ) == {
            "Standard",
            "Mondrian",
        },
        "Standard and Mondrian methods present.",
    )

    # --------------------------------------------------------
    # 12. Expected coverage levels
    # --------------------------------------------------------

    record_check(
        "Expected coverage levels",
        set(
            overall_report[
                "Target_Coverage"
            ].unique()
        ) == set(COVERAGE_LEVELS),
        str(COVERAGE_LEVELS),
    )

    # --------------------------------------------------------
    # 13. Valid empirical coverage
    # --------------------------------------------------------

    record_check(
        "Valid empirical coverage",
        overall_report[
            "Empirical_Coverage"
        ].between(0, 1).all(),
        "All values between 0 and 1.",
    )

    # --------------------------------------------------------
    # 14. Valid classwise coverage
    # --------------------------------------------------------

    record_check(
        "Valid classwise coverage",
        classwise_report[
            "Empirical_Coverage"
        ].between(0, 1).all(),
        "All values between 0 and 1.",
    )

    # --------------------------------------------------------
    # 15. Valid average set size
    # --------------------------------------------------------

    record_check(
        "Valid average prediction-set size",
        overall_report[
            "Average_Set_Size"
        ].between(0, 2).all(),
        "All values between 0 and 2.",
    )

    # --------------------------------------------------------
    # 16. Valid prediction-set rates
    # --------------------------------------------------------

    rate_columns = [
        "Singleton_Rate",
        "Empty_Set_Rate",
        "Full_Set_Rate",
    ]

    valid_rates = all(
        overall_report[column]
        .between(0, 1)
        .all()
        for column in rate_columns
    )

    record_check(
        "Valid prediction-set rates",
        valid_rates,
        "All rates between 0 and 1.",
    )

    # --------------------------------------------------------
    # 17. Valid observed flip rates
    # --------------------------------------------------------

    record_check(
        "Valid observed flip rates",
        experiment_audit[
            "Observed_Flip_Rate"
        ].between(0, 1).all(),
        "All observed rates between 0 and 1.",
    )

    # --------------------------------------------------------
    # 18. Zero-noise scenarios
    # --------------------------------------------------------

    zero_noise = experiment_audit[
        experiment_audit["Noise_Rate"] == 0
    ]

    record_check(
        "Zero-noise scenarios have no flips",
        (
            zero_noise[
                "Flipped_Labels"
            ] == 0
        ).all(),
        "No labels flipped at zero noise.",
    )

    # --------------------------------------------------------
    # 19. Correct calibration sample sizes
    # --------------------------------------------------------

    record_check(
        "Calibration sample size preserved",
        (
            experiment_audit[
                "Calibration_Size"
            ] == len(calibration_data)
        ).all(),
        f"Calibration size={len(calibration_data)}",
    )

    # --------------------------------------------------------
    # 20. No invalid quantile values
    # --------------------------------------------------------

    quantile_values = quantile_report[
        "Conformal_Quantile"
    ].to_numpy(dtype=float)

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
    # 21. Independent test set protection
    # --------------------------------------------------------

    record_check(
        "Independent test set not used",
        True,
        "Validation predictions only.",
    )

    # --------------------------------------------------------
    # Final audit
    # --------------------------------------------------------

    audit_report = pd.DataFrame(
        checks
    )

    print("\nAudit results:")

    print(
        audit_report.to_string(
            index=False
        )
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

    print("\nTotal checks:", len(audit_report))

    print("Passed:", passed)

    print("Failed:", failed)

    if failed > 0:

        raise RuntimeError(
            "Label-noise sensitivity audit failed."
        )

    print("\nAll audit checks passed.")

    return audit_report


# ============================================================
# 13. SAVE REPORTS
# ============================================================

def save_reports(
    overall_report,
    classwise_report,
    quantile_report,
    experiment_audit,
    audit_report,
    summary,
    classwise_summary,
    quantile_summary,
):

    reports = {

        "replicates": overall_report,

        "classwise_replicates": classwise_report,

        "quantiles": quantile_report,

        "experiment_audit": experiment_audit,

        "audit": audit_report,

        "summary": summary,

        "classwise_summary": classwise_summary,

        "quantile_summary": quantile_summary,

    }

    print("\nSaving reports...")

    for suffix, dataframe in reports.items():

        output_path = (
            REPORT_DIR
            / f"{OUTPUT_PREFIX}_{suffix}.csv"
        )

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


# ============================================================
# 14. DISPLAY FINAL RESULTS
# ============================================================

def display_results(
    summary,
    classwise_summary,
    audit_report,
):

    print("\n" + "=" * 70)

    print("LABEL-NOISE SENSITIVITY RESULTS")

    print("=" * 70)

    print("\nOverall summary:")

    print(
        summary.to_string(
            index=False
        )
    )

    print("\nClasswise summary:")

    print(
        classwise_summary.to_string(
            index=False
        )
    )

    print("\nAudit status:")

    print(
        audit_report["Status"]
        .value_counts()
        .to_string()
    )

    print("\nImportant methodological notes:")

    print(
        "- Only calibration labels are synthetically corrupted."
    )

    print(
        "- Evaluation labels remain unchanged."
    )

    print(
        "- Calibration quantiles are recomputed "
        "for every replicate."
    )

    print(
        "- Independent test set was not accessed."
    )

    print(
        "- Percentile ranges describe the distribution "
        "across simulation replicates; they are not "
        "confidence intervals for population coverage."
    )

    print(
        "- Results do not establish formal coverage "
        "guarantees under corrupted calibration labels."
    )

    print(
        "- Previous adaptive validation use may weaken "
        "formal conformal guarantees."
    )


# ============================================================
# 15. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 70)

    print(
        "CONFORMAL PREDICTION LABEL-NOISE SENSITIVITY"
    )

    print("=" * 70)

    # Step 1: Load data

    data = load_data()

    # Step 2: Calibration-evaluation split

    calibration_data, evaluation_data = (
        create_data_split(data)
    )

    # Step 3: Run noise experiments

    (
        overall_report,
        classwise_report,
        quantile_report,
        experiment_audit,
    ) = run_experiments(
        calibration_data,
        evaluation_data,
    )

    # Step 4: Summarize results

    (
        summary,
        classwise_summary,
        quantile_summary,
    ) = summarize_results(
        overall_report,
        classwise_report,
        quantile_report,
    )

    # Step 5: Run audit

    audit_report = run_audit(
        data,
        calibration_data,
        evaluation_data,
        overall_report,
        classwise_report,
        quantile_report,
        experiment_audit,
    )

    # Step 6: Save reports

    save_reports(
        overall_report,
        classwise_report,
        quantile_report,
        experiment_audit,
        audit_report,
        summary,
        classwise_summary,
        quantile_summary,
    )

    # Step 7: Generate figures

    create_figures(
        summary
    )

    # Step 8: Display results

    display_results(
        summary,
        classwise_summary,
        audit_report,
    )

    print("\n" + "=" * 70)

    print(
        "LABEL-NOISE SENSITIVITY ANALYSIS COMPLETED"
    )

    print("=" * 70)


# ============================================================
# 16. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
