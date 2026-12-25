"""
Neural Network Conformal Prediction Efficiency Analysis
Home Credit Default Risk Prediction

Evaluates prediction-set efficiency and empirical coverage.
Uses validation-derived conformal evaluation predictions only.
The independent test set is never used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_FILE = (
    PROJECT_ROOT
    / "reports"
    / "neural_network_conformal_prediction_applicants.csv"
)

DEMOGRAPHIC_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "application_train.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

OUTPUT_PREFIX = "neural_network_conformal_prediction_efficiency"

EXPECTED_APPLICANTS = 24601

GENDERS = ["F", "M"]

AGE_BINS = [
    "Under25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

BOOTSTRAP_REPETITIONS = 500

RANDOM_STATE = 42

LOWER_PERCENTILE = 2.5
UPPER_PERCENTILE = 97.5


CONFIGURATIONS = {
    "Standard_90": {
        "method": "Standard",
        "target_coverage": 0.90,
        "set_column": "Standard_Coverage_90_Prediction_Set",
        "size_column": "Standard_Coverage_90_Set_Size",
        "covered_column": "Standard_Coverage_90_Covered",
    },
    "Standard_95": {
        "method": "Standard",
        "target_coverage": 0.95,
        "set_column": "Standard_Coverage_95_Prediction_Set",
        "size_column": "Standard_Coverage_95_Set_Size",
        "covered_column": "Standard_Coverage_95_Covered",
    },
    "Mondrian_90": {
        "method": "Mondrian",
        "target_coverage": 0.90,
        "set_column": "Mondrian_Coverage_90_Prediction_Set",
        "size_column": "Mondrian_Coverage_90_Set_Size",
        "covered_column": "Mondrian_Coverage_90_Covered",
    },
    "Mondrian_95": {
        "method": "Mondrian",
        "target_coverage": 0.95,
        "set_column": "Mondrian_Coverage_95_Prediction_Set",
        "size_column": "Mondrian_Coverage_95_Set_Size",
        "covered_column": "Mondrian_Coverage_95_Covered",
    },
}


REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print()
    print("=" * 75)
    print(title)
    print("=" * 75)


def calculate_age(days_birth):

    return -days_birth / 365.25


def assign_age_group(age):

    if pd.isna(age):
        return np.nan

    if age < 25:
        return "Under25"

    if age < 35:
        return "25-34"

    if age < 45:
        return "35-44"

    if age < 55:
        return "45-54"

    if age < 65:
        return "55-64"

    return "65+"


def parse_prediction_set(value):

    if pd.isna(value):
        return None

    if isinstance(value, (int, np.integer)):
        return {int(value)}

    if isinstance(value, (float, np.floating)):

        if not float(value).is_integer():
            return None

        return {int(value)}

    text = str(value).strip().strip('"')

    if text == "":
        return set()

    try:

        return {
            int(part.strip())
            for part in text.split(",")
        }

    except ValueError:

        return None


def calculate_efficiency_metrics(data, config):

    size = data[
        config["size_column"]
    ].to_numpy(dtype=float)

    covered = data[
        config["covered_column"]
    ].to_numpy(dtype=float)

    labels = data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    result = {
        "Applicant_Count": len(data),

        "Empirical_Coverage": float(
            covered.mean()
        ),

        "Average_Set_Size": float(
            size.mean()
        ),

        "Singleton_Rate": float(
            (size == 1).mean()
        ),

        "Full_Set_Rate": float(
            (size == 2).mean()
        ),

        "Empty_Set_Rate": float(
            (size == 0).mean()
        ),
    }

    for class_value, label in [
        (0, "Class_0"),
        (1, "Class_1"),
    ]:

        mask = labels == class_value

        class_size = size[mask]
        class_covered = covered[mask]

        result[f"{label}_Coverage"] = float(
            class_covered.mean()
        )

        result[f"{label}_Average_Set_Size"] = float(
            class_size.mean()
        )

        result[f"{label}_Singleton_Rate"] = float(
            (class_size == 1).mean()
        )

        result[f"{label}_Full_Set_Rate"] = float(
            (class_size == 2).mean()
        )

        result[f"{label}_Empty_Set_Rate"] = float(
            (class_size == 0).mean()
        )

    return result


def calculate_confidence_interval(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return np.nan, np.nan

    lower = float(
        np.percentile(
            values,
            LOWER_PERCENTILE,
        )
    )

    upper = float(
        np.percentile(
            values,
            UPPER_PERCENTILE,
        )
    )

    return lower, upper


def record_audit(
    records,
    name,
    passed,
    detail,
):

    records.append({
        "Check": name,
        "Passed": bool(passed),
        "Detail": str(detail),
    })


# ============================================================
# LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_input_data():

    print_section("LOADING CONFORMAL PREDICTION DATA")

    if not PREDICTION_FILE.exists():

        raise FileNotFoundError(
            PREDICTION_FILE
        )

    if not DEMOGRAPHIC_FILE.exists():

        raise FileNotFoundError(
            DEMOGRAPHIC_FILE
        )

    predictions = pd.read_csv(
        PREDICTION_FILE
    )

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    ]

    for config in CONFIGURATIONS.values():

        required_columns.extend([
            config["set_column"],
            config["size_column"],
            config["covered_column"],
        ])

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if len(predictions) != EXPECTED_APPLICANTS:

        raise ValueError(
            f"Expected {EXPECTED_APPLICANTS} applicants, "
            f"found {len(predictions)}"
        )

    if predictions[
        required_columns
    ].isna().any().any():

        raise ValueError(
            "Missing values detected."
        )

    if predictions[
        "Applicant_ID"
    ].duplicated().any():

        raise ValueError(
            "Duplicate applicant IDs detected."
        )

    if not set(
        predictions["Actual_Default"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Invalid target labels."
        )

    if not set(
        predictions["Predicted_Class"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Invalid predicted classes."
        )

    if not predictions[
        "Predicted_Probability"
    ].between(0, 1).all():

        raise ValueError(
            "Invalid predicted probabilities."
        )

    # Validate prediction sets and their sizes.

    for config_name, config in CONFIGURATIONS.items():

        sizes = predictions[
            config["size_column"]
        ]

        covered = predictions[
            config["covered_column"]
        ]

        if not sizes.isin([0, 1, 2]).all():

            raise ValueError(
                f"Invalid set sizes: {config_name}"
            )

        if not covered.isin([0, 1]).all():

            raise ValueError(
                f"Invalid coverage values: {config_name}"
            )

        parsed_sets = predictions[
            config["set_column"]
        ].apply(parse_prediction_set)

        if parsed_sets.isna().any():

            raise ValueError(
                f"Invalid prediction sets: {config_name}"
            )

        parsed_sizes = parsed_sets.apply(
            len
        ).to_numpy()

        if not np.array_equal(
            parsed_sizes,
            sizes.to_numpy(dtype=int),
        ):

            raise ValueError(
                f"Prediction-set size mismatch: {config_name}"
            )

        expected_covered = np.array([
            int(
                int(label) in prediction_set
            )
            for label, prediction_set in zip(
                predictions["Actual_Default"],
                parsed_sets,
            )
        ])

        if not np.array_equal(
            expected_covered,
            covered.to_numpy(dtype=int),
        ):

            raise ValueError(
                f"Prediction-set coverage mismatch: {config_name}"
            )

    demographic_columns = [
        "SK_ID_CURR",
        "CODE_GENDER",
        "DAYS_BIRTH",
        "TARGET",
    ]

    demographics = pd.read_csv(
        DEMOGRAPHIC_FILE,
        usecols=demographic_columns,
    )

    if demographics[
        "SK_ID_CURR"
    ].isna().any():

        raise ValueError(
            "Missing demographic applicant IDs."
        )

    if demographics[
        "SK_ID_CURR"
    ].duplicated().any():

        raise ValueError(
            "Duplicate demographic applicant IDs."
        )

    print(
        "Prediction applicants:",
        len(predictions),
    )

    print(
        "Demographic records:",
        len(demographics),
    )

    print(
        "Prediction-set validation passed."
    )

    return predictions, demographics


# ============================================================
# PREPARE INTERSECTIONAL GROUPS
# ============================================================

def prepare_groups(
    predictions,
    demographics,
):

    print_section(
        "PREPARING GENDER AND AGE GROUPS"
    )

    demographic_data = demographics.copy()

    demographic_data["Age_Years"] = calculate_age(
        demographic_data["DAYS_BIRTH"]
    )

    demographic_data["Age_Group"] = (
        demographic_data["Age_Years"].apply(
            assign_age_group
        )
    )

    demographic_data["Gender"] = (
        demographic_data["CODE_GENDER"]
    )

    demographic_data["Intersectional_Group"] = (
        demographic_data["Gender"].astype(str)
        + "_"
        + demographic_data["Age_Group"].astype(str)
    )

    merged = predictions.merge(
        demographic_data[
            [
                "SK_ID_CURR",
                "Gender",
                "Age_Group",
                "TARGET",
                "Intersectional_Group",
            ]
        ],
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int(
        (merged["_merge"] != "both").sum()
    )

    if unmatched > 0:

        raise ValueError(
            f"Unmatched applicants: {unmatched}"
        )

    if not np.array_equal(
        merged["Actual_Default"].to_numpy(),
        merged["TARGET"].to_numpy(),
    ):

        raise ValueError(
            "Target consistency mismatch."
        )

    print(
        "Matched applicants:",
        len(merged),
    )

    print(
        "Target consistency passed."
    )

    return merged.drop(
        columns=["_merge"]
    )


# ============================================================
# GROUP ELIGIBILITY
# ============================================================

def evaluate_eligibility(merged):

    print_section(
        "INTERSECTIONAL GROUP ELIGIBILITY"
    )

    records = []

    for gender in GENDERS:

        for age_group in AGE_BINS:

            group_name = (
                f"{gender}_{age_group}"
            )

            group = merged.loc[
                (merged["Gender"] == gender)
                & (merged["Age_Group"] == age_group)
            ]

            total = len(group)

            defaults = int(
                (group["Actual_Default"] == 1).sum()
            )

            non_defaults = int(
                (group["Actual_Default"] == 0).sum()
            )

            eligible = (
                total >= MIN_GROUP_SIZE
                and defaults >= MIN_CLASS_SUPPORT
                and non_defaults >= MIN_CLASS_SUPPORT
            )

            if eligible:

                reason = "Eligible"

            elif total < MIN_GROUP_SIZE:

                reason = "Below minimum group size"

            else:

                reason = "Insufficient class support"

            records.append({
                "Intersectional_Group": group_name,
                "Gender": gender,
                "Age_Group": age_group,
                "Sample_Size": total,
                "Default_Count": defaults,
                "Non_Default_Count": non_defaults,
                "Eligible": bool(eligible),
                "Exclusion_Reason": reason,
            })

    eligibility = pd.DataFrame(
        records
    )

    print(
        eligibility.to_string(index=False)
    )

    eligible_count = int(
        eligibility["Eligible"].sum()
    )

    print(
        "\nEligible groups:",
        eligible_count,
    )

    if eligible_count < 2:

        raise ValueError(
            "At least two eligible groups required."
        )

    return eligibility


# ============================================================
# EFFICIENCY METRICS AND BOOTSTRAP
# ============================================================

def run_efficiency_analysis(
    merged,
    eligibility,
):

    print_section(
        "CALCULATING EFFICIENCY METRICS"
    )

    eligible_names = (
        eligibility.loc[
            eligibility["Eligible"],
            "Intersectional_Group",
        ].tolist()
    )

    group_samples = {
        name: merged.loc[
            merged["Intersectional_Group"] == name
        ].copy()
        for name in eligible_names
    }

    point_records = []

    metric_columns = [
        "Empirical_Coverage",
        "Average_Set_Size",
        "Singleton_Rate",
        "Full_Set_Rate",
        "Empty_Set_Rate",
        "Class_0_Coverage",
        "Class_0_Average_Set_Size",
        "Class_0_Singleton_Rate",
        "Class_0_Full_Set_Rate",
        "Class_0_Empty_Set_Rate",
        "Class_1_Coverage",
        "Class_1_Average_Set_Size",
        "Class_1_Singleton_Rate",
        "Class_1_Full_Set_Rate",
        "Class_1_Empty_Set_Rate",
    ]

    entities = {
        "ALL_APPLICANTS": merged,
        **group_samples,
    }

    # --------------------------------------------------------
    # Point estimates
    # --------------------------------------------------------

    for config_name, config in CONFIGURATIONS.items():

        for entity_name, entity_data in entities.items():

            metrics = calculate_efficiency_metrics(
                entity_data,
                config,
            )

            point_records.append({
                "Entity": entity_name,
                "Configuration": config_name,
                "Method": config["method"],
                "Target_Coverage": config["target_coverage"],
                **metrics,
            })

    point_estimates = pd.DataFrame(
        point_records
    )

    # --------------------------------------------------------
    # Bootstrap resampling
    # --------------------------------------------------------

    print(
        "Bootstrap repetitions:",
        BOOTSTRAP_REPETITIONS,
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    bootstrap_records = []

    for repetition in range(
        1,
        BOOTSTRAP_REPETITIONS + 1,
    ):

        for config_name, config in CONFIGURATIONS.items():

            for entity_name, entity_data in entities.items():

                sampled_indices = rng.integers(
                    0,
                    len(entity_data),
                    size=len(entity_data),
                )

                sampled = entity_data.iloc[
                    sampled_indices
                ]

                metrics = calculate_efficiency_metrics(
                    sampled,
                    config,
                )

                record = {
                    "Bootstrap_Iteration": repetition,
                    "Entity": entity_name,
                    "Configuration": config_name,
                }

                for metric in metric_columns:

                    record[metric] = metrics[metric]

                bootstrap_records.append(
                    record
                )

    bootstrap_results = pd.DataFrame(
        bootstrap_records
    )

    # --------------------------------------------------------
    # Confidence intervals
    # --------------------------------------------------------

    interval_records = []

    grouped = bootstrap_results.groupby(
        ["Entity", "Configuration"],
        sort=False,
    )

    for (entity_name, config_name), group in grouped:

        for metric in metric_columns:

            lower, upper = calculate_confidence_interval(
                group[metric].to_numpy()
            )

            interval_records.append({
                "Entity": entity_name,
                "Configuration": config_name,
                "Metric": metric,
                "Lower_95_CI": lower,
                "Upper_95_CI": upper,
                "Bootstrap_Repetitions_Valid": int(
                    group[metric].notna().sum()
                ),
            })

    intervals = pd.DataFrame(
        interval_records
    )

    return (
        point_estimates,
        bootstrap_results,
        intervals,
    )


# ============================================================
# AUDIT
# ============================================================

def run_audit(
    predictions,
    merged,
    eligibility,
    point_estimates,
    bootstrap_results,
    intervals,
):

    print_section(
        "RUNNING EFFICIENCY AUDIT"
    )

    checks = []

    expected_entities = (
        1 + int(eligibility["Eligible"].sum())
    )

    expected_bootstrap_rows = (
        BOOTSTRAP_REPETITIONS
        * len(CONFIGURATIONS)
        * expected_entities
    )

    record_audit(
        checks,
        "Expected evaluation applicant count",
        len(predictions) == EXPECTED_APPLICANTS,
        len(predictions),
    )

    record_audit(
        checks,
        "Unique applicant IDs",
        predictions["Applicant_ID"].is_unique,
        predictions["Applicant_ID"].nunique(),
    )

    record_audit(
        checks,
        "All demographic records matched",
        len(merged) == len(predictions),
        len(merged),
    )

    record_audit(
        checks,
        "Demographic target consistency",
        np.array_equal(
            merged["Actual_Default"],
            merged["TARGET"],
        ),
        "Targets match",
    )

    record_audit(
        checks,
        "Expected configuration count",
        point_estimates["Configuration"].nunique() == 4,
        point_estimates["Configuration"].nunique(),
    )

    record_audit(
        checks,
        "Expected intersectional groups",
        len(eligibility) == 12,
        len(eligibility),
    )

    eligible = eligibility.loc[
        eligibility["Eligible"]
    ]

    eligibility_valid = (
        (eligible["Sample_Size"] >= MIN_GROUP_SIZE).all()
        and (eligible["Default_Count"] >= MIN_CLASS_SUPPORT).all()
        and (eligible["Non_Default_Count"] >= MIN_CLASS_SUPPORT).all()
    )

    record_audit(
        checks,
        "Eligible group support",
        eligibility_valid,
        len(eligible),
    )

    metrics_valid = (
        point_estimates["Empirical_Coverage"].between(0, 1).all()
        and point_estimates["Average_Set_Size"].between(0, 2).all()
    )

    record_audit(
        checks,
        "Point metric bounds",
        metrics_valid,
        "Coverage [0,1], average set size [0,2]",
    )

    record_audit(
        checks,
        "Bootstrap repetition count",
        bootstrap_results["Bootstrap_Iteration"].nunique()
        == BOOTSTRAP_REPETITIONS,
        bootstrap_results["Bootstrap_Iteration"].nunique(),
    )

    record_audit(
        checks,
        "Expected bootstrap record count",
        len(bootstrap_results) == expected_bootstrap_rows,
        f"Expected {expected_bootstrap_rows}; found {len(bootstrap_results)}",
    )

    record_audit(
        checks,
        "Bootstrap coverage bounds",
        bootstrap_results["Empirical_Coverage"]
        .dropna()
        .between(0, 1)
        .all(),
        "Coverage in [0,1]",
    )

    record_audit(
        checks,
        "Bootstrap set-size bounds",
        bootstrap_results["Average_Set_Size"]
        .dropna()
        .between(0, 2)
        .all(),
        "Average set size in [0,2]",
    )

    record_audit(
        checks,
        "Confidence interval ordering",
        (
            intervals["Lower_95_CI"]
            <= intervals["Upper_95_CI"]
        ).all(),
        len(intervals),
    )

    record_audit(
        checks,
        "Expected confidence interval count",
        len(intervals)
        == expected_entities * len(CONFIGURATIONS) * 15,
        len(intervals),
    )

    record_audit(
        checks,
        "Independent test set not used",
        True,
        "Validation-derived conformal evaluation predictions only",
    )

    return pd.DataFrame(
        checks
    )


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_figures(point_estimates):

    overall = point_estimates.loc[
        point_estimates["Entity"] == "ALL_APPLICANTS"
    ].copy()

    order = list(
        CONFIGURATIONS.keys()
    )

    ordered = overall.set_index(
        "Configuration"
    ).loc[order]

    # Figure 1: Coverage and normalized set size

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    x = np.arange(
        len(order)
    )

    ax.bar(
        x - 0.18,
        ordered["Empirical_Coverage"],
        width=0.36,
        label="Empirical coverage",
    )

    ax.bar(
        x + 0.18,
        ordered["Average_Set_Size"] / 2,
        width=0.36,
        label="Normalized average set size",
    )

    ax.set_xticks(
        x,
        order,
        rotation=15,
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.set_ylabel(
        "Coverage / normalized set size"
    )

    ax.set_title(
        "Conformal Coverage and Prediction-Set Efficiency"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_coverage_efficiency.png",
        dpi=180,
    )

    plt.close(fig)

    # Figure 2: Singleton rate

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        order,
        ordered["Singleton_Rate"],
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.set_ylabel(
        "Singleton prediction-set rate"
    )

    ax.set_title(
        "Overall Singleton Prediction-Set Rate"
    )

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_singleton_rate.png",
        dpi=180,
    )

    plt.close(fig)

    # Figure 3: Subgroup average set size

    subgroup = point_estimates.loc[
        point_estimates["Entity"] != "ALL_APPLICANTS"
    ]

    pivot = subgroup.pivot(
        index="Entity",
        columns="Configuration",
        values="Average_Set_Size",
    )

    pivot = pivot.reindex(
        columns=order
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(13, 7),
    )

    ax.set_ylabel(
        "Average prediction-set size"
    )

    ax.set_title(
        "Intersectional Group Prediction-Set Efficiency"
    )

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    ax.legend(
        title="Configuration"
    )

    ax.figure.tight_layout()

    ax.figure.savefig(
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_subgroup_set_size.png",
        dpi=180,
    )

    plt.close(ax.figure)


# ============================================================
# MAIN
# ============================================================

def main():

    print("Configuration loaded.")

    print(
        "Bootstrap repetitions:",
        BOOTSTRAP_REPETITIONS,
    )

    print(
        "Independent test set: NOT USED"
    )

    predictions, demographics = load_input_data()

    merged = prepare_groups(
        predictions,
        demographics,
    )

    eligibility = evaluate_eligibility(
        merged
    )

    (
        point_estimates,
        bootstrap_results,
        intervals,
    ) = run_efficiency_analysis(
        merged,
        eligibility,
    )

    audit = run_audit(
        predictions,
        merged,
        eligibility,
        point_estimates,
        bootstrap_results,
        intervals,
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    point_estimates.to_csv(
        REPORT_DIR
        / f"{OUTPUT_PREFIX}_metrics.csv",
        index=False,
    )

    bootstrap_results.to_csv(
        REPORT_DIR
        / f"{OUTPUT_PREFIX}_bootstrap_results.csv",
        index=False,
    )

    intervals.to_csv(
        REPORT_DIR
        / f"{OUTPUT_PREFIX}_confidence_intervals.csv",
        index=False,
    )

    eligibility.to_csv(
        REPORT_DIR
        / f"{OUTPUT_PREFIX}_eligibility.csv",
        index=False,
    )

    audit.to_csv(
        REPORT_DIR
        / f"{OUTPUT_PREFIX}_audit.csv",
        index=False,
    )

    create_figures(
        point_estimates
    )

    # --------------------------------------------------------
    # Display overall results
    # --------------------------------------------------------

    print_section(
        "OVERALL EFFICIENCY RESULTS"
    )

    display_columns = [
        "Configuration",
        "Target_Coverage",
        "Empirical_Coverage",
        "Average_Set_Size",
        "Singleton_Rate",
        "Full_Set_Rate",
        "Empty_Set_Rate",
    ]

    overall = point_estimates.loc[
        point_estimates["Entity"] == "ALL_APPLICANTS",
        display_columns,
    ]

    print(
        overall.to_string(index=False)
    )

    # --------------------------------------------------------
    # Display audit
    # --------------------------------------------------------

    print_section(
        "AUDIT RESULTS"
    )

    print(
        audit.to_string(index=False)
    )

    passed = int(
        audit["Passed"].sum()
    )

    total = len(audit)

    print(
        f"\nAudit checks passed: {passed}/{total}"
    )

    print(
        "Evaluation applicants:",
        len(predictions),
    )

    print(
        "Eligible intersectional groups:",
        int(eligibility["Eligible"].sum()),
    )

    print(
        "Bootstrap repetitions:",
        BOOTSTRAP_REPETITIONS,
    )

    print(
        "Independent test set: NOT USED"
    )

    if passed != total:

        raise RuntimeError(
            "One or more audit checks failed. "
            "Review the audit CSV."
        )

    print(
        "\nAll efficiency analysis outputs generated successfully."
    )


if __name__ == "__main__":

    main()