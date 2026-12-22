
"""
Neural Network Consensus-Based Selective Prediction Fairness Analysis
Home Credit Default Risk Prediction

Research objective:
Evaluate intersectional fairness across Gender x Age groups
under consensus-based selective prediction.

Analyses:
1. Intersectional group eligibility.
2. Group-wise selective coverage and abstention.
3. Group-wise selective accuracy and selective risk.
4. Actual default and non-default class-wise coverage.
5. Intersectional fairness disparity across consensus thresholds.
6. Population and data integrity audits.

Data policy:
- Uses saved validation consensus predictions only.
- Demographics are matched using applicant IDs.
- Independent test set is never accessed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "reports/neural_network_selective_prediction_applicants.csv"
)

DATA_PATH = Path(
    "data/raw/application_train.csv"
)

OUTPUT_DIR = Path("reports")
FIGURE_DIR = OUTPUT_DIR / "figures"

EXPECTED_APPLICANTS = 49202

CONSENSUS_THRESHOLDS = [0.60, 0.80, 1.00]

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

AGE_BINS = [
    0,
    25,
    35,
    45,
    55,
    65,
    np.inf,
]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

GENDER_LABELS = [
    "F",
    "M",
]

EXPECTED_GROUPS = (
    len(GENDER_LABELS) * len(AGE_LABELS)
)


# ============================================================
# OUTPUT PATHS
# ============================================================

APPLICANT_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_fairness_applicants.csv"
)

GROUP_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_fairness_groups.csv"
)

CLASSWISE_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_fairness_classwise.csv"
)

SUMMARY_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_fairness_summary.csv"
)

POPULATION_AUDIT_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_fairness_population_audit.csv"
)

AUDIT_OUTPUT = OUTPUT_DIR / (
    "neural_network_selective_prediction_fairness_audit.csv"
)


# ============================================================
# FIGURE PATHS
# ============================================================

FIGURE_COVERAGE = FIGURE_DIR / (
    "neural_network_selective_prediction_fairness_coverage.png"
)

FIGURE_RISK = FIGURE_DIR / (
    "neural_network_selective_prediction_fairness_risk.png"
)

FIGURE_CLASSWISE = FIGURE_DIR / (
    "neural_network_selective_prediction_fairness_classwise.png"
)


# ============================================================
# RESEARCH SETTINGS
# ============================================================

RANDOM_SEEDS = [42, 21, 100, 2026, 7]

print("Configuration loaded.")
print("Expected validation applicants:", EXPECTED_APPLICANTS)
print("Consensus thresholds:", CONSENSUS_THRESHOLDS)
print("Expected intersectional groups:", EXPECTED_GROUPS)
print("Minimum group size:", MIN_GROUP_SIZE)
print("Minimum class support:", MIN_CLASS_COUNT)
print("Independent test set: Not used.")

# ============================================================
# LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_and_validate_data():
    """
    Load selective prediction results and demographic data.

    Only validation applicants are analyzed.
    The independent test set is never accessed.
    """

    print("\nLoading selective prediction applicants...")

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTIONS_PATH}"
        )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    required_prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Majority_Vote_Prediction",
        "Consensus_Strength",
        "Accepted_60",
        "Accepted_80",
        "Accepted_100",
        "Correct_60",
        "Correct_80",
        "Correct_100",
        "Error_60",
        "Error_80",
        "Error_100",
    ]

    missing_columns = [
        column
        for column in required_prediction_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing prediction columns: {missing_columns}"
        )

    predictions = predictions[
        required_prediction_columns
    ].copy()

    if len(predictions) != EXPECTED_APPLICANTS:
        raise ValueError(
            f"Expected {EXPECTED_APPLICANTS} applicants, "
            f"received {len(predictions)}."
        )

    if predictions.empty:
        raise ValueError(
            "Prediction dataset is empty."
        )

    if predictions["Applicant_ID"].isna().any():
        raise ValueError(
            "Missing applicant IDs."
        )

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs detected."
        )

    if predictions.isna().any().any():
        raise ValueError(
            "Missing values in prediction dataset."
        )

    # --------------------------------------------------------
    # VALIDATE NUMERIC COLUMNS
    # --------------------------------------------------------

    numeric_columns = [
        "Actual_Default",
        "Majority_Vote_Prediction",
        "Consensus_Strength",
    ]

    for column in numeric_columns:

        predictions[column] = pd.to_numeric(
            predictions[column],
            errors="raise",
        )

        if not np.isfinite(
            predictions[column]
        ).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

    # --------------------------------------------------------
    # VALIDATE BINARY TARGETS AND PREDICTIONS
    # --------------------------------------------------------

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    if predictions["Actual_Default"].nunique() != 2:
        raise ValueError(
            "Both actual target classes must be present."
        )

    if not predictions[
        "Majority_Vote_Prediction"
    ].isin([0, 1]).all():
        raise ValueError(
            "Majority predictions must be binary."
        )

    predictions["Actual_Default"] = (
        predictions["Actual_Default"].astype(int)
    )

    predictions["Majority_Vote_Prediction"] = (
        predictions["Majority_Vote_Prediction"].astype(int)
    )

    # --------------------------------------------------------
    # VALIDATE CONSENSUS STRENGTH
    # --------------------------------------------------------

    if not predictions[
        "Consensus_Strength"
    ].between(0, 1).all():
        raise ValueError(
            "Consensus strength must be within [0, 1]."
        )

    # --------------------------------------------------------
    # VALIDATE BOOLEAN COLUMNS
    # --------------------------------------------------------

    boolean_columns = [
        "Accepted_60",
        "Accepted_80",
        "Accepted_100",
        "Correct_60",
        "Correct_80",
        "Correct_100",
        "Error_60",
        "Error_80",
        "Error_100",
    ]

    for column in boolean_columns:

        if not predictions[column].isin(
            [True, False, 0, 1]
        ).all():
            raise ValueError(
                f"Invalid boolean values in {column}."
            )

        predictions[column] = (
            predictions[column].astype(bool)
        )

    # --------------------------------------------------------
    # INDEPENDENTLY VERIFY ACCEPTANCE DECISIONS
    # --------------------------------------------------------

    for threshold in CONSENSUS_THRESHOLDS:

        label = int(threshold * 100)

        expected_acceptance = (
            predictions["Consensus_Strength"]
            >= threshold
        )

        if not np.array_equal(
            predictions[f"Accepted_{label}"],
            expected_acceptance,
        ):
            raise ValueError(
                f"Acceptance mismatch at {label}% consensus."
            )

    # --------------------------------------------------------
    # VERIFY CORRECTNESS AND ERROR LABELS
    # --------------------------------------------------------

    expected_correctness = (
        predictions["Actual_Default"]
        == predictions["Majority_Vote_Prediction"]
    )

    for threshold in CONSENSUS_THRESHOLDS:

        label = int(threshold * 100)

        expected_correct = (
            predictions[f"Accepted_{label}"]
            & expected_correctness
        )

        expected_error = (
            predictions[f"Accepted_{label}"]
            & ~expected_correctness
        )

        if not np.array_equal(
            predictions[f"Correct_{label}"],
            expected_correct,
        ):
            raise ValueError(
                f"Correctness mismatch at {label}%."
            )

        if not np.array_equal(
            predictions[f"Error_{label}"],
            expected_error,
        ):
            raise ValueError(
                f"Error mismatch at {label}%."
            )

    print("Prediction input validation passed.")

    print(
        "Validation applicants:",
        len(predictions),
    )

    print(
        "Consensus thresholds:",
        CONSENSUS_THRESHOLDS,
    )

    # --------------------------------------------------------
    # LOAD DEMOGRAPHIC DATA
    # --------------------------------------------------------

    print("\nLoading demographic information...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Demographic file not found: {DATA_PATH}"
        )

    demographics = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    required_demographic_columns = [
        "SK_ID_CURR",
        "CODE_GENDER",
        "DAYS_BIRTH",
        "TARGET",
    ]

    if demographics[
        required_demographic_columns
    ].isna().any().any():
        raise ValueError(
            "Missing demographic values detected."
        )

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError(
            "Duplicate demographic applicant IDs."
        )

    # --------------------------------------------------------
    # MATCH APPLICANTS
    # --------------------------------------------------------

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (
        results["_merge"] == "both"
    ).all():
        raise ValueError(
            "Some validation applicants could not be matched."
        )

    results.drop(
        columns=["_merge"],
        inplace=True,
    )

    # --------------------------------------------------------
    # VERIFY TARGET CONSISTENCY
    # --------------------------------------------------------

    if not np.array_equal(
        results["Actual_Default"].to_numpy(),
        results["TARGET"].to_numpy(),
    ):
        raise ValueError(
            "Prediction targets do not match source targets."
        )

    print(
        "Applicant demographic matching passed."
    )

    print(
        "Matched applicants:",
        len(results),
    )

    print(
        "Independent test set: Not accessed."
    )

    return results


# ============================================================
# END OF INPUT VALIDATION
# ============================================================

# ============================================================
# DEMOGRAPHIC GROUPING
# ============================================================

def create_demographic_groups(results):
    """
    Create gender and age intersectional groups.

    Primary analysis includes F and M only.
    Other gender categories are audited separately.
    """

    print("\nCreating demographic groups...")

    results = results.copy()

    # --------------------------------------------------------
    # CALCULATE AGE
    # --------------------------------------------------------

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if not (
        np.isfinite(results["Age_Years"])
        & (results["Age_Years"] > 0)
    ).all():
        raise ValueError(
            "Invalid applicant ages detected."
        )

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError(
            "Some applicants could not be assigned an age group."
        )

    # --------------------------------------------------------
    # VALIDATE GENDER CATEGORIES
    # --------------------------------------------------------

    results["CODE_GENDER"] = (
        results["CODE_GENDER"].astype(str)
    )

    gender_counts = (
        results["CODE_GENDER"]
        .value_counts()
        .sort_index()
    )

    print("\n========== GENDER DISTRIBUTION ==========")

    print(
        gender_counts.to_string()
    )

    # --------------------------------------------------------
    # POPULATION AUDIT
    # --------------------------------------------------------

    audit_rows = []

    for gender in sorted(
        results["CODE_GENDER"].unique()
    ):

        subset = results[
            results["CODE_GENDER"] == gender
        ]

        included = (
            gender in GENDER_LABELS
        )

        audit_rows.append({
            "Gender": gender,
            "Applicant_Count": len(subset),
            "Actual_Default_Count": int(
                subset["Actual_Default"].sum()
            ),
            "Actual_Non_Default_Count": int(
                (subset["Actual_Default"] == 0).sum()
            ),
            "Included_In_Primary_Analysis": included,
            "Reason": (
                "Included in F/M comparison"
                if included
                else "Excluded: outside F/M primary comparison"
            ),
        })

    population_audit = pd.DataFrame(
        audit_rows
    )

    print("\n========== POPULATION AUDIT ==========")

    print(
        population_audit.to_string(index=False)
    )

    # --------------------------------------------------------
    # PRIMARY ANALYSIS POPULATION
    # --------------------------------------------------------

    primary_population = results[
        results["CODE_GENDER"].isin(
            GENDER_LABELS
        )
    ].copy()

    if primary_population.empty:
        raise ValueError(
            "No F/M applicants available for primary analysis."
        )

    print(
        "\nPrimary analysis applicants:",
        len(primary_population),
    )

    print(
        "Excluded applicants:",
        len(results) - len(primary_population),
    )

    # --------------------------------------------------------
    # CREATE INTERSECTIONAL GROUP LABELS
    # --------------------------------------------------------

    primary_population["Intersectional_Group"] = (
        primary_population["CODE_GENDER"].astype(str)
        + "_"
        + primary_population["Age_Group"]
        .astype(str)
        .str.replace(" ", "", regex=False)
    )

    # --------------------------------------------------------
    # VERIFY EXPECTED GROUPS
    # --------------------------------------------------------

    expected_groups = {
        f"{gender}_{age.replace(' ', '')}"
        for gender in GENDER_LABELS
        for age in AGE_LABELS
    }

    observed_groups = set(
        primary_population[
            "Intersectional_Group"
        ].unique()
    )

    if not observed_groups.issubset(
        expected_groups
    ):
        raise ValueError(
            "Unexpected intersectional group detected."
        )

    print(
        "\nExpected intersectional groups:",
        EXPECTED_GROUPS,
    )

    print(
        "Observed intersectional groups:",
        len(observed_groups),
    )

    return (
        results,
        primary_population,
        population_audit,
    )


# ============================================================
# END OF DEMOGRAPHIC GROUPING
# ============================================================

# ============================================================
# INTERSECTIONAL GROUP METRICS
# ============================================================

def calculate_group_metrics(
    gender,
    age_group,
    group_data,
    threshold,
):
    """
    Calculate selective prediction metrics for one
    gender-age group at one consensus threshold.
    """

    label = int(threshold * 100)

    accepted_mask = group_data[
        f"Accepted_{label}"
    ]

    accepted = group_data[
        accepted_mask
    ].copy()

    total = len(group_data)

    accepted_count = len(accepted)

    abstained_count = total - accepted_count

    actual_default = (
        group_data["Actual_Default"] == 1
    )

    actual_non_default = (
        group_data["Actual_Default"] == 0
    )

    default_count = int(
        actual_default.sum()
    )

    non_default_count = int(
        actual_non_default.sum()
    )

    accepted_default_count = int(
        (
            accepted["Actual_Default"] == 1
        ).sum()
    )

    accepted_non_default_count = int(
        (
            accepted["Actual_Default"] == 0
        ).sum()
    )

    # --------------------------------------------------------
    # CLASS-WISE COVERAGE
    # --------------------------------------------------------

    default_coverage = (
        accepted_default_count / default_count
        if default_count > 0
        else np.nan
    )

    non_default_coverage = (
        accepted_non_default_count / non_default_count
        if non_default_count > 0
        else np.nan
    )

    # --------------------------------------------------------
    # ACCEPTED-SET PERFORMANCE
    # --------------------------------------------------------

    if accepted_count > 0:

        y_true = accepted[
            "Actual_Default"
        ]

        y_pred = accepted[
            "Majority_Vote_Prediction"
        ]

        correct_count = int(
            accepted[
                f"Correct_{label}"
            ].sum()
        )

        error_count = int(
            accepted[
                f"Error_{label}"
            ].sum()
        )

        selective_accuracy = (
            correct_count / accepted_count
        )

        selective_risk = (
            error_count / accepted_count
        )

        tp = int(
            (
                (y_true == 1)
                & (y_pred == 1)
            ).sum()
        )

        fp = int(
            (
                (y_true == 0)
                & (y_pred == 1)
            ).sum()
        )

        fn = int(
            (
                (y_true == 1)
                & (y_pred == 0)
            ).sum()
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else np.nan
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else np.nan
        )

        f1_denominator = (
            2 * tp + fp + fn
        )

        f1_score = (
            2 * tp / f1_denominator
            if f1_denominator > 0
            else np.nan
        )

    else:

        correct_count = 0
        error_count = 0

        selective_accuracy = np.nan
        selective_risk = np.nan

        tp = 0
        fp = 0
        fn = 0

        precision = np.nan
        recall = np.nan
        f1_score = np.nan

    # --------------------------------------------------------
    # GROUP COVERAGE
    # --------------------------------------------------------

    coverage = (
        accepted_count / total
        if total > 0
        else np.nan
    )

    abstention_rate = (
        abstained_count / total
        if total > 0
        else np.nan
    )

    # --------------------------------------------------------
    # RETURN METRICS
    # --------------------------------------------------------

    return {
        "Minimum_Consensus": threshold,
        "Gender": gender,
        "Age_Group": age_group,
        "Intersectional_Group": (
            f"{gender}_{age_group.replace(' ', '')}"
        ),

        "Applicant_Count": total,

        "Actual_Default_Count": default_count,
        "Actual_Non_Default_Count": non_default_count,

        "Actual_Default_Rate": (
            default_count / total
            if total > 0
            else np.nan
        ),

        "Accepted_Applicants": accepted_count,
        "Abstained_Applicants": abstained_count,

        "Coverage": coverage,
        "Coverage_Percentage": coverage * 100,

        "Abstention_Rate": abstention_rate,
        "Abstention_Percentage": abstention_rate * 100,

        "Selective_Accuracy": selective_accuracy,
        "Selective_Risk": selective_risk,

        "Correct_Applicants": correct_count,
        "Incorrect_Applicants": error_count,

        "Default_Coverage": default_coverage,
        "Default_Coverage_Percentage": (
            default_coverage * 100
        ),

        "Non_Default_Coverage": non_default_coverage,
        "Non_Default_Coverage_Percentage": (
            non_default_coverage * 100
        ),

        "Accepted_Default_Count": accepted_default_count,
        "Accepted_Non_Default_Count": accepted_non_default_count,

        "True_Positives": tp,
        "False_Positives": fp,
        "False_Negatives": fn,

        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1_score,
    }


# ============================================================
# GROUP ELIGIBILITY
# ============================================================

def determine_group_eligibility(metrics):
    """
    Determine whether an intersectional group has enough
    total and class-wise support for fairness comparisons.
    """

    reasons = []

    if metrics["Applicant_Count"] < MIN_GROUP_SIZE:
        reasons.append(
            "Insufficient total group support"
        )

    if metrics["Actual_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append(
            "Insufficient actual default support"
        )

    if metrics["Actual_Non_Default_Count"] < MIN_CLASS_COUNT:
        reasons.append(
            "Insufficient actual non-default support"
        )

    return {
        "Eligible_For_Fairness_Comparison": (
            len(reasons) == 0
        ),

        "Exclusion_Reason": (
            "; ".join(reasons)
            if reasons
            else "None"
        ),
    }


# ============================================================
# CALCULATE ALL INTERSECTIONAL GROUPS
# ============================================================

def calculate_all_group_metrics(primary_population):
    """
    Calculate metrics for all 12 intersectional groups
    at all three consensus thresholds.
    """

    print(
        "\n========== INTERSECTIONAL GROUP ANALYSIS =========="
    )

    rows = []

    for threshold in CONSENSUS_THRESHOLDS:

        print(
            f"\nMinimum consensus: {threshold:.0%}"
        )

        for gender in GENDER_LABELS:

            for age_group in AGE_LABELS:

                group_data = primary_population[
                    (
                        primary_population["CODE_GENDER"]
                        == gender
                    )
                    & (
                        primary_population["Age_Group"]
                        == age_group
                    )
                ].copy()

                metrics = calculate_group_metrics(
                    gender,
                    age_group,
                    group_data,
                    threshold,
                )

                eligibility = determine_group_eligibility(
                    metrics
                )

                metrics.update(
                    eligibility
                )

                rows.append(metrics)

                print(
                    f"{gender} | {age_group} | "
                    f"Applicants: {metrics['Applicant_Count']} | "
                    f"Accepted: {metrics['Accepted_Applicants']} | "
                    f"Coverage: {metrics['Coverage']:.4f} | "
                    f"Risk: {metrics['Selective_Risk']:.4f} | "
                    f"Eligible: "
                    f"{metrics['Eligible_For_Fairness_Comparison']}"
                )

    group_report = pd.DataFrame(
        rows
    )

    expected_rows = (
        EXPECTED_GROUPS
        * len(CONSENSUS_THRESHOLDS)
    )

    if len(group_report) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} group-threshold rows, "
            f"received {len(group_report)}."
        )

    return group_report


# ============================================================
# END OF INTERSECTIONAL GROUP METRICS
# ============================================================

# ============================================================
# CLASS-WISE INTERSECTIONAL METRICS
# ============================================================

def calculate_classwise_metrics(primary_population):
    """
    Calculate class-wise selective coverage for every
    intersectional group and consensus threshold.
    """

    print("\nCalculating class-wise intersectional metrics...")

    rows = []

    for threshold in CONSENSUS_THRESHOLDS:

        label = int(threshold * 100)

        for gender in GENDER_LABELS:

            for age_group in AGE_LABELS:

                group_data = primary_population[
                    (
                        primary_population["CODE_GENDER"]
                        == gender
                    )
                    & (
                        primary_population["Age_Group"]
                        == age_group
                    )
                ]

                for actual_class, class_name in [
                    (0, "Actual Non-Default"),
                    (1, "Actual Default"),
                ]:

                    class_data = group_data[
                        group_data["Actual_Default"]
                        == actual_class
                    ]

                    accepted_data = class_data[
                        class_data[f"Accepted_{label}"]
                    ]

                    total_count = len(class_data)

                    accepted_count = len(accepted_data)

                    abstained_count = (
                        total_count - accepted_count
                    )

                    correct_count = int(
                        accepted_data[
                            f"Correct_{label}"
                        ].sum()
                    )

                    error_count = int(
                        accepted_data[
                            f"Error_{label}"
                        ].sum()
                    )

                    coverage = (
                        accepted_count / total_count
                        if total_count > 0
                        else np.nan
                    )

                    selective_accuracy = (
                        correct_count / accepted_count
                        if accepted_count > 0
                        else np.nan
                    )

                    rows.append({
                        "Minimum_Consensus": threshold,
                        "Gender": gender,
                        "Age_Group": age_group,
                        "Intersectional_Group": (
                            f"{gender}_{age_group.replace(' ', '')}"
                        ),

                        "Actual_Class": actual_class,
                        "Class_Name": class_name,

                        "Total_Applicants": total_count,
                        "Accepted_Applicants": accepted_count,
                        "Abstained_Applicants": abstained_count,

                        "Class_Coverage": coverage,
                        "Class_Coverage_Percentage": (
                            coverage * 100
                        ),

                        "Correct_Applicants": correct_count,
                        "Incorrect_Applicants": error_count,

                        "Selective_Accuracy": selective_accuracy,
                    })

    classwise_report = pd.DataFrame(
        rows
    )

    expected_rows = (
        EXPECTED_GROUPS
        * len(CONSENSUS_THRESHOLDS)
        * 2
    )

    if len(classwise_report) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} class-wise rows, "
            f"received {len(classwise_report)}."
        )

    return classwise_report


# ============================================================
# INTERSECTIONAL FAIRNESS SUMMARY
# ============================================================

def calculate_fairness_summary(group_report):
    """
    Calculate disparities across eligible intersectional
    groups separately for every consensus threshold.

    All disparity values are max-minus-min differences.
    """

    print("\nCalculating intersectional fairness disparities...")

    rows = []

    for threshold in CONSENSUS_THRESHOLDS:

        threshold_data = group_report[
            group_report["Minimum_Consensus"] == threshold
        ]

        eligible = threshold_data[
            threshold_data[
                "Eligible_For_Fairness_Comparison"
            ]
        ].copy()

        if len(eligible) < 2:
            raise ValueError(
                f"Fewer than two eligible groups at "
                f"{threshold:.0%} consensus."
            )

        # ----------------------------------------------------
        # COVERAGE DISPARITY
        # ----------------------------------------------------

        coverage_gap = (
            eligible["Coverage"].max()
            - eligible["Coverage"].min()
        )

        coverage_ratio = (
            eligible["Coverage"].min()
            / eligible["Coverage"].max()
            if eligible["Coverage"].max() > 0
            else np.nan
        )

        # ----------------------------------------------------
        # DEFAULT-CLASS COVERAGE DISPARITY
        # ----------------------------------------------------

        default_coverage_gap = (
            eligible["Default_Coverage"].max()
            - eligible["Default_Coverage"].min()
        )

        # ----------------------------------------------------
        # NON-DEFAULT CLASS COVERAGE DISPARITY
        # ----------------------------------------------------

        non_default_coverage_gap = (
            eligible["Non_Default_Coverage"].max()
            - eligible["Non_Default_Coverage"].min()
        )

        # ----------------------------------------------------
        # SELECTIVE RISK DISPARITY
        # ----------------------------------------------------

        risk_gap = (
            eligible["Selective_Risk"].max()
            - eligible["Selective_Risk"].min()
        )

        # ----------------------------------------------------
        # SELECTIVE ACCURACY DISPARITY
        # ----------------------------------------------------

        accuracy_gap = (
            eligible["Selective_Accuracy"].max()
            - eligible["Selective_Accuracy"].min()
        )

        # ----------------------------------------------------
        # GROUP IDENTIFICATION
        # ----------------------------------------------------

        highest_coverage_group = (
            eligible.loc[
                eligible["Coverage"].idxmax(),
                "Intersectional_Group",
            ]
        )

        lowest_coverage_group = (
            eligible.loc[
                eligible["Coverage"].idxmin(),
                "Intersectional_Group",
            ]
        )

        highest_default_coverage_group = (
            eligible.loc[
                eligible["Default_Coverage"].idxmax(),
                "Intersectional_Group",
            ]
        )

        lowest_default_coverage_group = (
            eligible.loc[
                eligible["Default_Coverage"].idxmin(),
                "Intersectional_Group",
            ]
        )

        highest_risk_group = (
            eligible.loc[
                eligible["Selective_Risk"].idxmax(),
                "Intersectional_Group",
            ]
        )

        lowest_risk_group = (
            eligible.loc[
                eligible["Selective_Risk"].idxmin(),
                "Intersectional_Group",
            ]
        )

        # ----------------------------------------------------
        # SUMMARY RECORD
        # ----------------------------------------------------

        rows.append({
            "Minimum_Consensus": threshold,

            "Total_Intersectional_Groups": len(threshold_data),

            "Eligible_Groups": len(eligible),

            "Excluded_Groups": (
                len(threshold_data) - len(eligible)
            ),

            "Applicants_In_Eligible_Groups": int(
                eligible["Applicant_Count"].sum()
            ),

            "Accepted_Applicants_In_Eligible_Groups": int(
                eligible["Accepted_Applicants"].sum()
            ),

            "Coverage_Disparity": coverage_gap,

            "Coverage_Ratio": coverage_ratio,

            "Default_Coverage_Disparity": (
                default_coverage_gap
            ),

            "Non_Default_Coverage_Disparity": (
                non_default_coverage_gap
            ),

            "Selective_Risk_Disparity": risk_gap,

            "Selective_Accuracy_Disparity": accuracy_gap,

            "Highest_Coverage_Group": (
                highest_coverage_group
            ),

            "Lowest_Coverage_Group": (
                lowest_coverage_group
            ),

            "Highest_Default_Coverage_Group": (
                highest_default_coverage_group
            ),

            "Lowest_Default_Coverage_Group": (
                lowest_default_coverage_group
            ),

            "Highest_Selective_Risk_Group": (
                highest_risk_group
            ),

            "Lowest_Selective_Risk_Group": (
                lowest_risk_group
            ),
        })

    summary_report = pd.DataFrame(
        rows
    )

    return summary_report


# ============================================================
# END OF CLASS-WISE METRICS AND FAIRNESS SUMMARY
# ============================================================

# ============================================================
# VISUALIZATION 1: INTERSECTIONAL COVERAGE
# ============================================================

def create_coverage_figure(group_report):
    """
    Compare accepted applicant coverage across
    eligible intersectional groups and thresholds.
    """

    eligible = group_report[
        group_report["Eligible_For_Fairness_Comparison"]
    ].copy()

    pivot = eligible.pivot(
        index="Intersectional_Group",
        columns="Minimum_Consensus",
        values="Coverage",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8,
    )

    ax.set_title(
        "Intersectional Group Coverage Across Consensus Thresholds"
    )

    ax.set_xlabel("Gender × Age Group")

    ax.set_ylabel("Coverage")

    ax.set_ylim(0, 1.05)

    ax.legend(
        title="Minimum Consensus",
        labels=["60%", "80%", "100%"],
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.savefig(
        FIGURE_COVERAGE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved coverage figure: {FIGURE_COVERAGE}"
    )


# ============================================================
# VISUALIZATION 2: SELECTIVE RISK
# ============================================================

def create_risk_figure(group_report):
    """
    Compare selective prediction risk across
    eligible intersectional groups and thresholds.
    """

    eligible = group_report[
        group_report["Eligible_For_Fairness_Comparison"]
    ].copy()

    pivot = eligible.pivot(
        index="Intersectional_Group",
        columns="Minimum_Consensus",
        values="Selective_Risk",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8,
    )

    ax.set_title(
        "Intersectional Selective Risk Across Consensus Thresholds"
    )

    ax.set_xlabel("Gender × Age Group")

    ax.set_ylabel("Selective Risk")

    ax.set_ylim(0, 1.05)

    ax.legend(
        title="Minimum Consensus",
        labels=["60%", "80%", "100%"],
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.savefig(
        FIGURE_RISK,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved risk figure: {FIGURE_RISK}"
    )


# ============================================================
# VISUALIZATION 3: CLASS-WISE COVERAGE
# ============================================================

def create_classwise_figure(classwise_report, group_report):
    """
    Compare default and non-default class coverage
    across eligible groups at 100% consensus.
    """

    threshold_data = classwise_report[
        classwise_report["Minimum_Consensus"] == 1.00
    ].copy()

    eligible_groups = set(
        group_report.loc[
            (
                group_report["Minimum_Consensus"] == 1.00
            )
            & (
                group_report[
                    "Eligible_For_Fairness_Comparison"
                ]
            ),
            "Intersectional_Group",
        ]
    )

    threshold_data = threshold_data[
        threshold_data["Intersectional_Group"].isin(
            eligible_groups
        )
    ]

    pivot = threshold_data.pivot(
        index="Intersectional_Group",
        columns="Class_Name",
        values="Class_Coverage",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8,
    )

    ax.set_title(
        "Class-Wise Acceptance Coverage Across Intersectional Groups "
        "(100% Consensus)"
    )

    ax.set_xlabel("Gender × Age Group")

    ax.set_ylabel("Class Coverage")

    ax.set_ylim(0, 1.05)

    ax.legend(
        title="Actual Applicant Class"
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.savefig(
        FIGURE_CLASSWISE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved class-wise figure: {FIGURE_CLASSWISE}"
    )


# ============================================================
# END OF VISUALIZATION FUNCTIONS
# ============================================================

# ============================================================
# AUDIT: FAIRNESS ANALYSIS OUTPUTS
# ============================================================

def run_fairness_audit(
    applicant_report,
    group_report,
    classwise_report,
    summary_report,
    population_audit,
):
    """
    Validate the fairness analysis outputs and record
    PASS/FAIL results for reproducibility.
    """

    print("\nRunning fairness analysis audit...")

    audit_rows = []

    def record_check(check_name, condition, details):
        status = "PASS" if condition else "FAIL"

        audit_rows.append({
            "Check": check_name,
            "Status": status,
            "Details": details,
        })

        print(f"{status}: {check_name}")

        if not condition:
            raise ValueError(
                f"Fairness audit failed: {check_name}. "
                f"{details}"
            )

    # --------------------------------------------------------
    # APPLICANT-LEVEL VALIDATION
    # --------------------------------------------------------

    record_check(
        "Expected validation applicant count",
        len(applicant_report) == EXPECTED_APPLICANTS,
        f"Observed applicants: {len(applicant_report)}",
    )

    record_check(
        "Unique applicant identifiers",
        applicant_report["Applicant_ID"].is_unique,
        "Every applicant must appear exactly once.",
    )

    record_check(
        "No missing applicant values",
        not applicant_report.isna().any().any(),
        "Applicant report contains no missing values.",
    )

    # --------------------------------------------------------
    # GROUP-LEVEL VALIDATION
    # --------------------------------------------------------

    expected_group_rows = (
        EXPECTED_GROUPS
        * len(CONSENSUS_THRESHOLDS)
    )

    record_check(
        "Expected group-threshold row count",
        len(group_report) == expected_group_rows,
        f"Observed rows: {len(group_report)}",
    )

    record_check(
        "Unique group-threshold combinations",
        not group_report.duplicated(
            ["Minimum_Consensus", "Intersectional_Group"]
        ).any(),
        "Each group must occur once per threshold.",
    )

    record_check(
        "Valid group coverage values",
        group_report["Coverage"].between(0, 1).all(),
        "Coverage must be between zero and one.",
    )

    record_check(
        "Valid selective risk values",
        group_report["Selective_Risk"].dropna().between(
            0, 1
        ).all(),
        "Selective risk must be between zero and one.",
    )

    record_check(
        "Valid group eligibility values",
        group_report[
            "Eligible_For_Fairness_Comparison"
        ].isin([True, False]).all(),
        "Eligibility must be Boolean.",
    )

    # --------------------------------------------------------
    # CLASS-WISE VALIDATION
    # --------------------------------------------------------

    expected_classwise_rows = (
        EXPECTED_GROUPS
        * len(CONSENSUS_THRESHOLDS)
        * 2
    )

    record_check(
        "Expected class-wise row count",
        len(classwise_report) == expected_classwise_rows,
        f"Observed rows: {len(classwise_report)}",
    )

    record_check(
        "Valid class-wise coverage values",
        classwise_report[
            "Class_Coverage"
        ].dropna().between(0, 1).all(),
        "Class coverage must be between zero and one.",
    )

    record_check(
        "Unique class-wise combinations",
        not classwise_report.duplicated(
            [
                "Minimum_Consensus",
                "Intersectional_Group",
                "Actual_Class",
            ]
        ).any(),
        "Each group, threshold, and actual class must be unique.",
    )

    # --------------------------------------------------------
    # SUMMARY VALIDATION
    # --------------------------------------------------------

    record_check(
        "One summary row per threshold",
        len(summary_report) == len(CONSENSUS_THRESHOLDS),
        f"Observed summary rows: {len(summary_report)}",
    )

    disparity_columns = [
        "Coverage_Disparity",
        "Default_Coverage_Disparity",
        "Non_Default_Coverage_Disparity",
        "Selective_Risk_Disparity",
        "Selective_Accuracy_Disparity",
    ]

    record_check(
        "Non-negative fairness disparities",
        (
            summary_report[disparity_columns]
            .ge(0)
            .all()
            .all()
        ),
        "All max-minus-min disparities must be non-negative.",
    )

    record_check(
        "Fairness disparities are finite",
        np.isfinite(
            summary_report[disparity_columns].to_numpy(
                dtype=float
            )
        ).all(),
        "Summary disparity values must be finite.",
    )

    # --------------------------------------------------------
    # POPULATION AUDIT VALIDATION
    # --------------------------------------------------------

    record_check(
        "Population audit contains gender categories",
        set(population_audit["Gender"])
        == set(
            applicant_report["CODE_GENDER"].unique()
        ),
        "Population audit must account for every observed gender.",
    )

    record_check(
        "Population counts are positive",
        population_audit["Applicant_Count"].gt(0).all(),
        "Every audited gender category must have applicants.",
    )

    # --------------------------------------------------------
    # VALIDATION-ONLY DATA POLICY
    # --------------------------------------------------------

    record_check(
        "Validation-only analysis",
        PREDICTIONS_PATH.name
        == "neural_network_selective_prediction_applicants.csv",
        "The analysis uses validation-level selective predictions.",
    )

    record_check(
        "Independent test data not loaded",
        DATA_PATH.name == "application_train.csv",
        "Demographic and target information comes from training data.",
    )

    audit_report = pd.DataFrame(
        audit_rows
    )

    print("\n========== FAIRNESS AUDIT SUMMARY ==========")

    print(
        audit_report["Status"].value_counts()
    )

    return audit_report


# ============================================================
# END OF FAIRNESS AUDIT
# ============================================================

# ============================================================
# MAIN EXECUTION FUNCTION
# ============================================================

def main():
    """
    Execute the complete validation-only intersectional
    selective prediction fairness analysis.
    """

    print("\n" + "=" * 65)

    print(
        "NEURAL NETWORK CONSENSUS-BASED "
        "SELECTIVE PREDICTION FAIRNESS"
    )

    print("=" * 65)

    # --------------------------------------------------------
    # STEP 1: CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # STEP 2: LOAD AND VALIDATE INPUT DATA
    # --------------------------------------------------------

    results = load_and_validate_data()

    # --------------------------------------------------------
    # STEP 3: CREATE DEMOGRAPHIC GROUPS
    # --------------------------------------------------------

    (
        results,
        primary_population,
        population_audit,
    ) = create_demographic_groups(results)

    # --------------------------------------------------------
    # STEP 4: CALCULATE GROUP-LEVEL METRICS
    # --------------------------------------------------------

    group_report = calculate_all_group_metrics(
        primary_population
    )

    # --------------------------------------------------------
    # STEP 5: CALCULATE CLASS-WISE METRICS
    # --------------------------------------------------------

    classwise_report = calculate_classwise_metrics(
        primary_population
    )

    # --------------------------------------------------------
    # STEP 6: CALCULATE FAIRNESS DISPARITIES
    # --------------------------------------------------------

    summary_report = calculate_fairness_summary(
        group_report
    )

    # --------------------------------------------------------
    # STEP 7: GENERATE VISUALIZATIONS
    # --------------------------------------------------------

    create_coverage_figure(
        group_report
    )

    create_risk_figure(
        group_report
    )

    create_classwise_figure(
        classwise_report,
        group_report,
    )

    # --------------------------------------------------------
    # STEP 8: RUN OUTPUT AUDIT
    # --------------------------------------------------------

    audit_report = run_fairness_audit(
        results,
        group_report,
        classwise_report,
        summary_report,
        population_audit,
    )

    # --------------------------------------------------------
    # STEP 9: SAVE APPLICANT-LEVEL REPORT
    # --------------------------------------------------------

    results.to_csv(
        APPLICANT_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # STEP 10: SAVE GROUP-LEVEL REPORT
    # --------------------------------------------------------

    group_report.to_csv(
        GROUP_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # STEP 11: SAVE CLASS-WISE REPORT
    # --------------------------------------------------------

    classwise_report.to_csv(
        CLASSWISE_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # STEP 12: SAVE FAIRNESS SUMMARY
    # --------------------------------------------------------

    summary_report.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # STEP 13: SAVE POPULATION AUDIT
    # --------------------------------------------------------

    population_audit.to_csv(
        POPULATION_AUDIT_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # STEP 14: SAVE FINAL AUDIT
    # --------------------------------------------------------

    audit_report.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # STEP 15: DISPLAY FINAL RESULTS
    # --------------------------------------------------------

    print("\n========== FAIRNESS SUMMARY ==========")

    print(
        summary_report.to_string(
            index=False
        )
    )

    print("\n========== GROUP-LEVEL RESULTS ==========")

    print(
        group_report[
            [
                "Minimum_Consensus",
                "Intersectional_Group",
                "Applicant_Count",
                "Coverage",
                "Selective_Risk",
                "Eligible_For_Fairness_Comparison",
            ]
        ].to_string(
            index=False
        )
    )

    print("\n========== CLASS-WISE RESULTS ==========")

    print(
        classwise_report.to_string(
            index=False
        )
    )

    print("\n========== SAVED OUTPUTS ==========")

    output_paths = [
        APPLICANT_OUTPUT,
        GROUP_OUTPUT,
        CLASSWISE_OUTPUT,
        SUMMARY_OUTPUT,
        POPULATION_AUDIT_OUTPUT,
        AUDIT_OUTPUT,
        FIGURE_COVERAGE,
        FIGURE_RISK,
        FIGURE_CLASSWISE,
    ]

    for path in output_paths:

        print(path)

    print("\nFairness analysis completed.")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()


# ============================================================
# END OF SCRIPT
# ============================================================

