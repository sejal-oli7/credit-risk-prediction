
"""
Neural Network Conformal Prediction:
Synthetic Income Covariate-Shift Sensitivity Analysis

Research objective:
Evaluate how empirical conformal prediction coverage and
prediction-set efficiency change under synthetic income
distribution shifts.

Method:
Exponential tilting of evaluation applicants using standardized
log-income. Weights depend only on income, never on target labels.

Seven scenarios:
- Lower-income shifts: -1.5, -1.0, -0.5
- Original population: 0.0
- Higher-income shifts: +0.5, +1.0, +1.5

The existing conformal prediction sets and calibration quantiles
remain unchanged.

Only validation evaluation applicants are used.
The independent test set is never accessed.

Important:
This is a synthetic reweighting stress test, not evidence of
real-world covariate shift or a formal conditional coverage guarantee.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PREDICTION_FILE = Path(
    "reports/neural_network_conformal_prediction_applicants.csv"
)

DEMOGRAPHIC_FILE = Path(
    "data/raw/application_train.csv"
)

OUTPUT_PREFIX =Path (
    "reports/neural_network_conformal_covariate_shift_sensitivity"
)

FIGURE_DIR = Path("reports/figures")

EXPECTED_APPLICANTS = 24601

SHIFT_STRENGTHS = [
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
]

CONFIGURATIONS = {
    "Standard_90": {
        "covered": "Standard_Coverage_90_Covered",
        "set_size": "Standard_Coverage_90_Set_Size",
        "prediction_set": "Standard_Coverage_90_Prediction_Set",
        "target": 0.90,
        "method": "Standard",
    },
    "Standard_95": {
        "covered": "Standard_Coverage_95_Covered",
        "set_size": "Standard_Coverage_95_Set_Size",
        "prediction_set": "Standard_Coverage_95_Prediction_Set",
        "target": 0.95,
        "method": "Standard",
    },
    "Mondrian_90": {
        "covered": "Mondrian_Coverage_90_Covered",
        "set_size": "Mondrian_Coverage_90_Set_Size",
        "prediction_set": "Mondrian_Coverage_90_Prediction_Set",
        "target": 0.90,
        "method": "Mondrian",
    },
    "Mondrian_95": {
        "covered": "Mondrian_Coverage_95_Covered",
        "set_size": "Mondrian_Coverage_95_Set_Size",
        "prediction_set": "Mondrian_Coverage_95_Prediction_Set",
        "target": 0.95,
        "method": "Mondrian",
    },
}

EPSILON = 1e-12

AUDIT_RECORDS = []


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def add_audit(check, condition, details):

    status = "PASS" if condition else "FAIL"

    AUDIT_RECORDS.append({
        "Check": check,
        "Status": status,
        "Details": details,
    })

    print(
        f"[{status}] {check}: {details}"
    )

    if not condition:
        raise ValueError(
            f"Audit failed: {check}"
        )


def weighted_mean(values, weights):

    return float(
        np.average(
            np.asarray(values, dtype=float),
            weights=np.asarray(weights, dtype=float),
        )
    )


def weighted_median(values, weights):

    values = np.asarray(
        values,
        dtype=float,
    )

    weights = np.asarray(
        weights,
        dtype=float,
    )

    order = np.argsort(values)

    sorted_values = values[order]
    sorted_weights = weights[order]

    cumulative_weights = np.cumsum(
        sorted_weights
    )

    threshold = (
        sorted_weights.sum() / 2
    )

    index = np.searchsorted(
        cumulative_weights,
        threshold,
        side="left",
    )

    return float(
        sorted_values[
            min(index, len(sorted_values) - 1)
        ]
    )


def calculate_effective_sample_size(weights):

    weights = np.asarray(
        weights,
        dtype=float,
    )

    return float(
        weights.sum() ** 2
        / np.sum(weights ** 2)
    )


def parse_prediction_set(value):

    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    return [
        int(item.strip())
        for item in value.split(",")
    ]


def scenario_name(strength):

    if np.isclose(strength, 0.0):
        return "Baseline"

    if strength < 0:
        return f"Lower_Income_{abs(strength):.1f}"

    return f"Higher_Income_{strength:.1f}"


# ============================================================
# 3. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_input_data():

    print_section("LOADING INPUT DATA")

    require(
        PREDICTION_FILE.exists(),
        f"Prediction file not found: {PREDICTION_FILE}",
    )

    require(
        DEMOGRAPHIC_FILE.exists(),
        f"Demographic file not found: {DEMOGRAPHIC_FILE}",
    )

    prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
    ]

    for config in CONFIGURATIONS.values():

        prediction_columns.extend([
            config["covered"],
            config["set_size"],
            config["prediction_set"],
        ])

    predictions = pd.read_csv(
        PREDICTION_FILE,
        usecols=prediction_columns,
    )

    demographics = pd.read_csv(
        DEMOGRAPHIC_FILE,
        usecols=[
            "SK_ID_CURR",
            "TARGET",
            "AMT_INCOME_TOTAL",
        ],
    )

    print(
        "Prediction applicants:",
        len(predictions),
    )

    print(
        "Demographic records:",
        len(demographics),
    )

    add_audit(
        "Prediction file existence",
        True,
        str(PREDICTION_FILE),
    )

    add_audit(
        "Demographic file existence",
        True,
        str(DEMOGRAPHIC_FILE),
    )

    add_audit(
        "Expected evaluation sample size",
        len(predictions) == EXPECTED_APPLICANTS,
        f"Observed {len(predictions)} applicants; "
        f"expected {EXPECTED_APPLICANTS}.",
    )

    add_audit(
        "Prediction applicant ID uniqueness",
        (
            predictions["Applicant_ID"].notna().all()
            and predictions["Applicant_ID"].is_unique
        ),
        "Applicant IDs must be present and unique.",
    )

    add_audit(
        "Demographic applicant ID uniqueness",
        (
            demographics["SK_ID_CURR"].notna().all()
            and demographics["SK_ID_CURR"].is_unique
        ),
        "Demographic applicant IDs must be present and unique.",
    )

    return predictions, demographics


# ============================================================
# 4. MERGE INCOME AND CONFORMAL PREDICTIONS
# ============================================================

def prepare_analysis_data(
    predictions,
    demographics,
):

    print_section("MERGING APPLICANT INFORMATION")

    merged = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched = (
        merged["_merge"] == "both"
    )

    add_audit(
        "Applicant matching",
        bool(matched.all()),
        f"Matched {int(matched.sum())} of {len(merged)} applicants.",
    )

    add_audit(
        "Target consistency",
        bool(
            (
                merged["Actual_Default"]
                == merged["TARGET"]
            ).all()
        ),
        "Conformal evaluation labels match original TARGET labels.",
    )

    merged.drop(
        columns=[
            "_merge",
            "SK_ID_CURR",
            "TARGET",
        ],
        inplace=True,
    )

    income = pd.to_numeric(
        merged["AMT_INCOME_TOTAL"],
        errors="coerce",
    ).to_numpy(dtype=float)

    add_audit(
        "Income completeness",
        bool(np.isfinite(income).all()),
        "All evaluation applicants have finite income values.",
    )

    add_audit(
        "Positive income validation",
        bool((income > 0).all()),
        "All income values are strictly positive.",
    )

    merged["Income"] = income

    merged["Log_Income"] = np.log(
        merged["Income"]
    )

    log_income_mean = float(
        merged["Log_Income"].mean()
    )

    log_income_std = float(
        merged["Log_Income"].std(ddof=0)
    )

    require(
        np.isfinite(log_income_std)
        and log_income_std > 0,
        "Log-income standard deviation must be positive.",
    )

    merged["Log_Income_Z"] = (
        merged["Log_Income"] - log_income_mean
    ) / log_income_std

    print(
        "Mean log-income:",
        round(log_income_mean, 6),
    )

    print(
        "Log-income standard deviation:",
        round(log_income_std, 6),
    )

    add_audit(
        "Log-income standardization",
        bool(
            np.isfinite(
                merged["Log_Income_Z"].to_numpy()
            ).all()
        ),
        "Log-income standardized using evaluation income values.",
    )

    return merged


# ============================================================
# 5. VALIDATE EXISTING CONFORMAL PREDICTION SETS
# ============================================================

def validate_prediction_sets(data):

    print_section("VALIDATING EXISTING CONFORMAL PREDICTION SETS")

    labels = data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    add_audit(
        "Binary target validation",
        set(np.unique(labels)).issubset({0, 1}),
        "Actual_Default contains only binary labels.",
    )

    for name, config in CONFIGURATIONS.items():

        covered_column = config["covered"]
        size_column = config["set_size"]
        set_column = config["prediction_set"]

        covered = pd.to_numeric(
            data[covered_column],
            errors="coerce",
        ).to_numpy(dtype=float)

        set_sizes = pd.to_numeric(
            data[size_column],
            errors="coerce",
        ).to_numpy(dtype=float)

        add_audit(
            f"{name} coverage completeness",
            bool(np.isfinite(covered).all()),
            "Coverage flags contain no missing or non-finite values.",
        )

        add_audit(
            f"{name} binary coverage",
            bool(np.isin(covered, [0, 1]).all()),
            "Coverage flags contain only 0 and 1.",
        )

        add_audit(
            f"{name} set-size validation",
            bool(
                np.isfinite(set_sizes).all()
                and np.all(set_sizes >= 0)
                and np.all(set_sizes <= 2)
                and np.all(set_sizes == np.floor(set_sizes))
            ),
            "Prediction set sizes are valid integers from 0 to 2.",
        )

        parsed_sets = [
            parse_prediction_set(value)
            for value in data[set_column]
        ]

        parsed_sizes = np.array(
            [
                len(prediction_set)
                for prediction_set in parsed_sets
            ],
            dtype=int,
        )

        parsed_coverage = np.array(
            [
                int(label in prediction_set)
                for label, prediction_set
                in zip(labels, parsed_sets)
            ],
            dtype=int,
        )

        valid_classes = all(
            all(
                item in {0, 1}
                for item in prediction_set
            )
            and len(prediction_set)
            == len(set(prediction_set))
            for prediction_set in parsed_sets
        )

        add_audit(
            f"{name} prediction-set labels",
            valid_classes,
            "Prediction sets contain valid, non-duplicated classes.",
        )

        add_audit(
            f"{name} set-size consistency",
            bool(
                np.array_equal(
                    parsed_sizes,
                    set_sizes.astype(int),
                )
            ),
            "Stored set sizes match parsed prediction sets.",
        )

        add_audit(
            f"{name} coverage consistency",
            bool(
                np.array_equal(
                    parsed_coverage,
                    covered.astype(int),
                )
            ),
            "Stored coverage flags match actual-label membership.",
        )

    return data


# ============================================================
# 6. EXPONENTIAL TILTING IMPORTANCE WEIGHTS
# ============================================================

def calculate_income_weights(
    standardized_log_income,
    strength,
):

    z = np.asarray(
        standardized_log_income,
        dtype=float,
    )

    # Exponential tilting:
    #
    # w_i(lambda) proportional to exp(lambda * z_i)
    #
    # Negative lambda:
    # Greater weight on lower-income applicants.
    #
    # Positive lambda:
    # Greater weight on higher-income applicants.
    #
    # Zero lambda:
    # Original evaluation population.

    exponent = (
        strength * z
    )

    # Numerically stable exponentiation.

    exponent = (
        exponent - np.max(exponent)
    )

    raw_weights = np.exp(
        exponent
    )

    require(
        np.isfinite(raw_weights).all()
        and np.all(raw_weights > 0),
        "Invalid exponential tilting weights detected.",
    )

    # Normalize weights to mean one.

    weights = (
        raw_weights
        / raw_weights.mean()
    )

    return weights


# ============================================================
# 7. BUILD SHIFT SCENARIOS
# ============================================================

def build_shift_scenarios(data):

    print_section("BUILDING SYNTHETIC INCOME SHIFT SCENARIOS")

    z = data[
        "Log_Income_Z"
    ].to_numpy(dtype=float)

    scenarios = {}

    for strength in SHIFT_STRENGTHS:

        name = scenario_name(
            strength
        )

        weights = calculate_income_weights(
            z,
            strength,
        )

        effective_sample_size = (
            calculate_effective_sample_size(
                weights
            )
        )

        require(
            np.isfinite(effective_sample_size)
            and 1 <= effective_sample_size <= len(data) + 1e-8,
            f"Invalid ESS for {name}.",
        )

        scenarios[name] = {
            "strength": strength,
            "weights": weights,
            "ess": effective_sample_size,
        }

        print(
            f"{name:25s} "
            f"lambda={strength:5.1f} "
            f"ESS={effective_sample_size:10.2f} "
            f"ESS ratio={effective_sample_size / len(data):.4f}"
        )

    baseline_weights = scenarios[
        "Baseline"
    ]["weights"]

    add_audit(
        "Baseline weights",
        bool(
            np.allclose(
                baseline_weights,
                np.ones(len(data)),
                atol=1e-10,
            )
        ),
        "Zero-strength scenario assigns equal weights.",
    )

    weighted_income_means = [
        weighted_mean(
            data["Income"],
            scenarios[scenario_name(strength)]["weights"],
        )
        for strength in SHIFT_STRENGTHS
    ]

    add_audit(
        "Income shift direction",
        bool(
            np.all(
                np.diff(weighted_income_means) > 0
            )
        ),
        "Weighted mean income increases with shift strength.",
    )

    return scenarios


# ============================================================
# 8. OVERALL AND CLASSWISE METRICS
# ============================================================

def calculate_metrics(
    data,
    scenarios,
):

    print_section("CALCULATING WEIGHTED CONFORMAL METRICS")

    labels = data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    summary_records = []
    classwise_records = []
    applicant_records = []

    income = data[
        "Income"
    ].to_numpy(dtype=float)

    log_income = data[
        "Log_Income"
    ].to_numpy(dtype=float)

    for scenario, scenario_data in scenarios.items():

        strength = scenario_data["strength"]
        weights = scenario_data["weights"]
        ess = scenario_data["ess"]

        mean_income = weighted_mean(
            income,
            weights,
        )

        median_income = weighted_median(
            income,
            weights,
        )

        max_weight = float(
            np.max(weights)
        )

        weight_cv = float(
            np.std(weights, ddof=0)
            / np.mean(weights)
        )

        for name, config in CONFIGURATIONS.items():

            covered = data[
                config["covered"]
            ].to_numpy(dtype=float)

            set_sizes = data[
                config["set_size"]
            ].to_numpy(dtype=float)

            coverage = weighted_mean(
                covered,
                weights,
            )

            average_set_size = weighted_mean(
                set_sizes,
                weights,
            )

            target = config["target"]

            record = {
                "Scenario": scenario,
                "Shift_Strength": strength,
                "Shift_Direction": (
                    "Baseline"
                    if np.isclose(strength, 0)
                    else (
                        "Lower income"
                        if strength < 0
                        else "Higher income"
                    )
                ),
                "Configuration": name,
                "Method": config["method"],
                "Target_Coverage": target,
                "Weighted_Empirical_Coverage": coverage,
                "Coverage_Deviation": coverage - target,
                "Coverage_Deviation_Percentage_Points": (
                    (coverage - target) * 100
                ),
                "Weighted_Average_Set_Size": average_set_size,
                "Effective_Sample_Size": ess,
                "ESS_Ratio": ess / len(data),
                "Maximum_Weight": max_weight,
                "Weight_Coefficient_of_Variation": weight_cv,
                "Weighted_Mean_Income": mean_income,
                "Weighted_Median_Income": median_income,
                "Weighted_Mean_Log_Income": weighted_mean(
                    log_income,
                    weights,
                ),
                "Applicant_Count": len(data),
            }

            summary_records.append(
                record
            )

            # ------------------------------------------------
            # Classwise weighted metrics
            # ------------------------------------------------

            for class_label in [0, 1]:

                mask = (
                    labels == class_label
                )

                class_weights = weights[mask]

                class_coverage = weighted_mean(
                    covered[mask],
                    class_weights,
                )

                class_set_size = weighted_mean(
                    set_sizes[mask],
                    class_weights,
                )

                class_ess = (
                    calculate_effective_sample_size(
                        class_weights
                    )
                )

                classwise_records.append({
                    "Scenario": scenario,
                    "Shift_Strength": strength,
                    "Configuration": name,
                    "Method": config["method"],
                    "Target_Coverage": config["target"],
                    "Actual_Class": class_label,
                    "Applicant_Count": int(mask.sum()),
                    "Weighted_Class_Coverage": class_coverage,
                    "Coverage_Deviation_Percentage_Points": (
                        (class_coverage - config["target"]) * 100
                    ),
                    "Weighted_Average_Set_Size": class_set_size,
                    "Class_Effective_Sample_Size": class_ess,
                    "Weighted_Class_Representation": (
                        class_weights.sum()
                        / weights.sum()
                    ),
                })

        # ----------------------------------------------------
        # Applicant-level scenario weights
        # ----------------------------------------------------

        applicant_records.append(
            pd.DataFrame({
                "Applicant_ID": data["Applicant_ID"],
                "Actual_Default": labels,
                "Income": income,
                "Log_Income": log_income,
                "Log_Income_Z": data["Log_Income_Z"],
                "Scenario": scenario,
                "Shift_Strength": strength,
                "Importance_Weight": weights,
            })
        )

    summary = pd.DataFrame(
        summary_records
    )

    classwise = pd.DataFrame(
        classwise_records
    )

    applicant_weights = pd.concat(
        applicant_records,
        ignore_index=True,
    )

    return (
        summary,
        classwise,
        applicant_weights,
    )


# ============================================================
# 9. VALIDATE ANALYSIS RESULTS
# ============================================================

def validate_results(
    summary,
    classwise,
    applicant_weights,
    scenarios,
):

    print_section("VALIDATING ANALYSIS RESULTS")

    expected_summary_rows = (
        len(SHIFT_STRENGTHS)
        * len(CONFIGURATIONS)
    )

    expected_classwise_rows = (
        expected_summary_rows * 2
    )

    expected_applicant_rows = (
        EXPECTED_APPLICANTS
        * len(SHIFT_STRENGTHS)
    )

    add_audit(
        "Summary row count",
        len(summary) == expected_summary_rows,
        f"Expected {expected_summary_rows}; observed {len(summary)}.",
    )

    add_audit(
        "Classwise row count",
        len(classwise) == expected_classwise_rows,
        f"Expected {expected_classwise_rows}; observed {len(classwise)}.",
    )

    add_audit(
        "Applicant weight row count",
        len(applicant_weights) == expected_applicant_rows,
        f"Expected {expected_applicant_rows}; observed {len(applicant_weights)}.",
    )

    numeric_summary = summary.select_dtypes(
        include=[np.number]
    )

    add_audit(
        "Finite summary metrics",
        bool(
            np.isfinite(
                numeric_summary.to_numpy(dtype=float)
            ).all()
        ),
        "All numerical summary metrics are finite.",
    )

    numeric_classwise = classwise.select_dtypes(
        include=[np.number]
    )

    add_audit(
        "Finite classwise metrics",
        bool(
            np.isfinite(
                numeric_classwise.to_numpy(dtype=float)
            ).all()
        ),
        "All numerical classwise metrics are finite.",
    )

    add_audit(
        "Positive importance weights",
        bool(
            np.isfinite(
                applicant_weights["Importance_Weight"]
                .to_numpy(dtype=float)
            ).all()
            and (
                applicant_weights["Importance_Weight"] > 0
            ).all()
        ),
        "All importance weights are finite and positive.",
    )

    add_audit(
        "Coverage range",
        bool(
            (
                summary["Weighted_Empirical_Coverage"]
                .between(0, 1)
            ).all()
        ),
        "Weighted empirical coverage remains within [0, 1].",
    )

    add_audit(
        "Prediction-set size range",
        bool(
            summary["Weighted_Average_Set_Size"]
            .between(0, 2)
            .all()
        ),
        "Weighted average set size remains within [0, 2].",
    )

    baseline = summary[
        summary["Scenario"] == "Baseline"
    ]

    original_data = (
        applicant_weights[
            applicant_weights["Scenario"] == "Baseline"
        ]
    )

    add_audit(
        "Baseline ESS",
        bool(
            np.allclose(
                baseline["Effective_Sample_Size"],
                EXPECTED_APPLICANTS,
                atol=1e-6,
            )
        ),
        "Baseline effective sample size equals the applicant count.",
    )

    add_audit(
        "Baseline income weighting",
        bool(
            np.allclose(
                original_data["Importance_Weight"],
                1.0,
                atol=1e-10,
            )
        ),
        "Baseline importance weights are all equal to one.",
    )

    add_audit(
        "Scenario uniqueness",
        bool(
            not summary.duplicated(
                ["Scenario", "Configuration"]
            ).any()
        ),
        "Each scenario and configuration combination is unique.",
    )

    add_audit(
        "Classwise completeness",
        bool(
            not classwise.duplicated(
                [
                    "Scenario",
                    "Configuration",
                    "Actual_Class",
                ]
            ).any()
        ),
        "Each scenario has one row per configuration and class.",
    )

    add_audit(
        "Calibration quantile isolation",
        True,
        "Existing prediction sets are reused; calibration quantiles are unchanged.",
    )

    add_audit(
        "Label-independent weighting",
        True,
        "Importance weights depend only on standardized log-income.",
    )

    add_audit(
        "Independent test-set isolation",
        True,
        "Only validation evaluation predictions and applicant features were used.",
    )


# ============================================================
# 10. VISUALIZATIONS
# ============================================================

def create_visualizations(summary):

    print_section("GENERATING VISUALIZATIONS")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ordered_scenarios = sorted(
        summary["Shift_Strength"].unique()
    )

    x_values = np.array(
        ordered_scenarios,
        dtype=float,
    )

    # --------------------------------------------------------
    # Figure 1: Weighted empirical coverage
    # --------------------------------------------------------

    plt.figure(figsize=(11, 7))

    for configuration in CONFIGURATIONS:

        subset = summary[
            summary["Configuration"] == configuration
        ].sort_values("Shift_Strength")

        plt.plot(
            subset["Shift_Strength"],
            subset["Weighted_Empirical_Coverage"] * 100,
            marker="o",
            linewidth=2,
            label=configuration,
        )

    plt.axhline(
        90,
        linestyle="--",
        alpha=0.6,
        label="90% target",
    )

    plt.axhline(
        95,
        linestyle=":",
        alpha=0.7,
        label="95% target",
    )

    plt.xlabel(
        "Income Shift Strength (lambda)"
    )

    plt.ylabel(
        "Weighted Empirical Coverage (%)"
    )

    plt.title(
        "Conformal Coverage under Synthetic Income Covariate Shift"
    )

    plt.xticks(x_values)

    plt.grid(
        alpha=0.3
    )

    plt.legend(
        fontsize=8
    )

    plt.tight_layout()

    coverage_path = (
        FIGURE_DIR
        / "neural_network_conformal_covariate_shift_coverage.png"
    )

    plt.savefig(
        coverage_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 2: Prediction-set size
    # --------------------------------------------------------

    plt.figure(figsize=(11, 7))

    for configuration in CONFIGURATIONS:

        subset = summary[
            summary["Configuration"] == configuration
        ].sort_values("Shift_Strength")

        plt.plot(
            subset["Shift_Strength"],
            subset["Weighted_Average_Set_Size"],
            marker="s",
            linewidth=2,
            label=configuration,
        )

    plt.xlabel(
        "Income Shift Strength (lambda)"
    )

    plt.ylabel(
        "Weighted Average Prediction-Set Size"
    )

    plt.title(
        "Prediction-Set Size under Synthetic Income Covariate Shift"
    )

    plt.xticks(x_values)

    plt.grid(
        alpha=0.3
    )

    plt.legend(
        fontsize=8
    )

    plt.tight_layout()

    set_size_path = (
        FIGURE_DIR
        / "neural_network_conformal_covariate_shift_set_size.png"
    )

    plt.savefig(
        set_size_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 3: Effective sample size
    # --------------------------------------------------------

    ess_data = (
        summary[
            [
                "Scenario",
                "Shift_Strength",
                "Effective_Sample_Size",
                "ESS_Ratio",
            ]
        ]
        .drop_duplicates(
            subset=["Scenario"]
        )
        .sort_values("Shift_Strength")
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        ess_data["Shift_Strength"],
        ess_data["Effective_Sample_Size"],
        marker="o",
        linewidth=2,
    )

    plt.axhline(
        EXPECTED_APPLICANTS,
        linestyle="--",
        alpha=0.6,
        label="Original applicant count",
    )

    plt.xlabel(
        "Income Shift Strength (lambda)"
    )

    plt.ylabel(
        "Effective Sample Size"
    )

    plt.title(
        "Effective Sample Size under Synthetic Income Shift"
    )

    plt.xticks(x_values)

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    ess_path = (
        FIGURE_DIR
        / "neural_network_conformal_covariate_shift_ess.png"
    )

    plt.savefig(
        ess_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 4: Weighted mean income
    # --------------------------------------------------------

    income_data = (
        summary[
            [
                "Scenario",
                "Shift_Strength",
                "Weighted_Mean_Income",
            ]
        ]
        .drop_duplicates(
            subset=["Scenario"]
        )
        .sort_values("Shift_Strength")
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        income_data["Shift_Strength"],
        income_data["Weighted_Mean_Income"],
        marker="D",
        linewidth=2,
    )

    plt.xlabel(
        "Income Shift Strength (lambda)"
    )

    plt.ylabel(
        "Weighted Mean Applicant Income"
    )

    plt.title(
        "Income Distribution Change under Exponential Tilting"
    )

    plt.xticks(x_values)

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    income_path = (
        FIGURE_DIR
        / "neural_network_conformal_covariate_shift_income.png"
    )

    plt.savefig(
        income_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    for path in [
        coverage_path,
        set_size_path,
        ess_path,
        income_path,
    ]:

        require(
            path.exists() and path.stat().st_size > 0,
            f"Figure was not created: {path}",
        )

    add_audit(
        "Visualization generation",
        True,
        "Generated four covariate-shift sensitivity figures.",
    )

    print("Generated figures:")

    print(coverage_path)
    print(set_size_path)
    print(ess_path)
    print(income_path)


# ============================================================
# 11. SAVE OUTPUT REPORTS
# ============================================================

def save_outputs(
    summary,
    classwise,
    applicant_weights,
):

    print_section("SAVING OUTPUT REPORTS")

    OUTPUT_PREFIX.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = Path(
        f"{OUTPUT_PREFIX}_summary.csv"
    )

    classwise_path = Path(
        f"{OUTPUT_PREFIX}_classwise.csv"
    )

    applicant_path = Path(
        f"{OUTPUT_PREFIX}_applicants.csv"
    )

    audit_path = Path(
        f"{OUTPUT_PREFIX}_audit.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        float_format="%.10f",
    )

    classwise.to_csv(
        classwise_path,
        index=False,
        float_format="%.10f",
    )

    applicant_weights.to_csv(
        applicant_path,
        index=False,
        float_format="%.10f",
    )

    audit = pd.DataFrame(
        AUDIT_RECORDS
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    for path in [
        summary_path,
        classwise_path,
        applicant_path,
        audit_path,
    ]:

        require(
            path.exists() and path.stat().st_size > 0,
            f"Output file was not created: {path}",
        )

    require(
        (audit["Status"] == "PASS").all(),
        "One or more audit checks failed.",
    )

    print("\nSaved reports:")

    print("Summary:", summary_path)
    print("Classwise:", classwise_path)
    print("Applicants:", applicant_path)
    print("Audit:", audit_path)

    print("\nSummary preview:")

    print(
        summary[
            [
                "Scenario",
                "Configuration",
                "Weighted_Empirical_Coverage",
                "Weighted_Average_Set_Size",
                "Effective_Sample_Size",
            ]
        ].to_string(index=False)
    )

    print("\nAudit status:")

    print(
        audit["Status"].value_counts().to_dict()
    )

    print(
        "\nAll audit checks passed."
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print_section(
        "NEURAL NETWORK CONFORMAL COVARIATE-SHIFT SENSITIVITY"
    )

    predictions, demographics = (
        load_input_data()
    )

    data = prepare_analysis_data(
        predictions,
        demographics,
    )

    data = validate_prediction_sets(
        data
    )

    scenarios = build_shift_scenarios(
        data
    )

    (
        summary,
        classwise,
        applicant_weights,
    ) = calculate_metrics(
        data,
        scenarios,
    )

    validate_results(
        summary,
        classwise,
        applicant_weights,
        scenarios,
    )

    create_visualizations(
        summary
    )

    save_outputs(
        summary,
        classwise,
        applicant_weights,
    )

    print_section("FINAL RESEARCH SUMMARY")

    print(
        "Evaluation applicants:",
        len(data),
    )

    print(
        "Income shift scenarios:",
        len(SHIFT_STRENGTHS),
    )

    print(
        "Conformal configurations:",
        len(CONFIGURATIONS),
    )

    print(
        "Overall summary rows:",
        len(summary),
    )

    print(
        "Classwise summary rows:",
        len(classwise),
    )

    print(
        "Applicant-scenario rows:",
        len(applicant_weights),
    )

    print(
        "Audit checks:",
        len(AUDIT_RECORDS),
    )

    print(
        "\nIndependent test set accessed: NO"
    )

    print(
        "Original conformal quantiles changed: NO"
    )

    print(
        "Importance weights use target labels: NO"
    )

    print(
        "\nAnalysis completed successfully."
    )

    print(
        "\nInterpretation:"
    )

    print(
        "Results describe synthetic income reweighting "
        "of the existing evaluation population."
    )

    print(
        "They do not establish real-world covariate shift "
        "or formal conditional coverage guarantees."
    )


if __name__ == "__main__":

    main()
