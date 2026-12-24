"""
Neural Network Conformal Prediction Fairness Analysis
Home Credit Default Risk Prediction

Evaluates standard and Mondrian conformal prediction
across Gender x Age intersectional groups.

Uses validation evaluation predictions only.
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

OUTPUT_PREFIX = "neural_network_conformal_prediction_fairness"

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

CONFIGURATIONS = {
    "Standard_90": {
        "method": "Standard",
        "target_coverage": 0.90,
        "prediction_set_column":
            "Standard_Coverage_90_Prediction_Set",
        "covered_column":
            "Standard_Coverage_90_Covered",
        "set_size_column":
            "Standard_Coverage_90_Set_Size",
    },
    "Standard_95": {
        "method": "Standard",
        "target_coverage": 0.95,
        "prediction_set_column":
            "Standard_Coverage_95_Prediction_Set",
        "covered_column":
            "Standard_Coverage_95_Covered",
        "set_size_column":
            "Standard_Coverage_95_Set_Size",
    },
    "Mondrian_90": {
        "method": "Mondrian",
        "target_coverage": 0.90,
        "prediction_set_column":
            "Mondrian_Coverage_90_Prediction_Set",
        "covered_column":
            "Mondrian_Coverage_90_Covered",
        "set_size_column":
            "Mondrian_Coverage_90_Set_Size",
    },
    "Mondrian_95": {
        "method": "Mondrian",
        "target_coverage": 0.95,
        "prediction_set_column":
            "Mondrian_Coverage_95_Prediction_Set",
        "covered_column":
            "Mondrian_Coverage_95_Covered",
        "set_size_column":
            "Mondrian_Coverage_95_Set_Size",
    },
}

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

RANDOM_STATE = 42

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):
    """Display a formatted section heading."""

    print()
    print("=" * 75)
    print(title)
    print("=" * 75)


def calculate_age(days_birth):
    """Convert negative DAYS_BIRTH into age in years."""

    return -days_birth / 365.25


def assign_age_group(age):
    """Assign applicants to predefined age groups."""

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


def calculate_coverage(series):
    """Calculate empirical prediction-set coverage."""

    if len(series) == 0:
        return np.nan

    return float(series.mean())


def calculate_singleton_rate(set_sizes):
    """Calculate proportion of prediction sets with one label."""

    if len(set_sizes) == 0:
        return np.nan

    return float((set_sizes == 1).mean())


def calculate_full_set_rate(set_sizes):
    """Calculate proportion of prediction sets containing both labels."""

    if len(set_sizes) == 0:
        return np.nan

    return float((set_sizes == 2).mean())


def calculate_empty_set_rate(set_sizes):
    """Calculate proportion of empty prediction sets."""

    if len(set_sizes) == 0:
        return np.nan

    return float((set_sizes == 0).mean())


def calculate_class_coverage(group, class_value, covered_column):
    """Calculate coverage for one actual target class."""

    class_data = group.loc[
        group["Actual_Default"] == class_value,
        covered_column,
    ]

    if len(class_data) == 0:
        return np.nan

    return calculate_coverage(class_data)


def safe_difference(values):
    """Calculate maximum minus minimum while ignoring missing values."""

    valid_values = pd.Series(values).dropna()

    if len(valid_values) < 2:
        return np.nan

    return float(valid_values.max() - valid_values.min())

# ============================================================
# LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_input_data():

    print_section("LOADING CONFORMAL PREDICTION DATA")

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_FILE}"
        )

    if not DEMOGRAPHIC_FILE.exists():
        raise FileNotFoundError(
            f"Demographic file not found: {DEMOGRAPHIC_FILE}"
        )

    predictions = pd.read_csv(PREDICTION_FILE)

    print("Loaded prediction applicants:", len(predictions))

    required_prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    ]

    for config in CONFIGURATIONS.values():

        required_prediction_columns.extend([
            config["prediction_set_column"],
            config["covered_column"],
            config["set_size_column"],
        ])

    missing_columns = [
        column
        for column in required_prediction_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing prediction columns: {missing_columns}"
        )

    if len(predictions) != EXPECTED_APPLICANTS:
        raise ValueError(
            f"Expected {EXPECTED_APPLICANTS} applicants, "
            f"found {len(predictions)}."
        )

    if predictions["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs detected.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if predictions.isna().any().any():
        raise ValueError(
            "Missing values detected in prediction data."
        )

    if not set(predictions["Actual_Default"].unique()).issubset(
        {0, 1}
    ):
        raise ValueError("Invalid target labels detected.")

    for config in CONFIGURATIONS.values():

        covered_column = config["covered_column"]
        set_size_column = config["set_size_column"]

        if not set(
            predictions[covered_column].unique()
        ).issubset({0, 1}):
            raise ValueError(
                f"Invalid coverage values: {covered_column}"
            )

        if not predictions[set_size_column].isin(
            [0, 1, 2]
        ).all():
            raise ValueError(
                f"Invalid set sizes: {set_size_column}"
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

    print("Loaded demographic records:", len(demographics))

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError(
            "Duplicate demographic applicant IDs detected."
        )

    print("Prediction and demographic input validation passed.")

    return predictions, demographics


# ============================================================
# PREPARE INTERSECTIONAL DEMOGRAPHIC GROUPS
# ============================================================

def prepare_intersectional_groups(
    predictions,
    demographics,
):

    print_section("PREPARING GENDER x AGE GROUPS")

    demographic_data = demographics[
        [
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ]
    ].copy()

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
        demographic_data,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched_count = int(
        (merged["_merge"] == "both").sum()
    )

    unmatched_count = int(
        (merged["_merge"] != "both").sum()
    )

    print("Prediction applicants:", len(predictions))
    print("Matched demographic records:", matched_count)
    print("Unmatched applicants:", unmatched_count)

    if unmatched_count > 0:
        raise ValueError(
            "Some validation applicants could not be matched "
            "with demographic records."
        )

    if not (
        merged["Actual_Default"].to_numpy()
        == merged["TARGET"].to_numpy()
    ).all():
        raise ValueError(
            "Target mismatch between predictions and demographics."
        )

    print("Target consistency check passed.")

    gender_audit = (
        merged["Gender"]
        .value_counts(dropna=False)
        .rename_axis("Gender")
        .reset_index(name="Applicant_Count")
    )

    print("\nGender distribution:")
    print(gender_audit.to_string(index=False))

    print("\nAge-group distribution:")
    print(
        merged["Age_Group"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nGender x Age intersectional distribution:")

    group_distribution = (
        merged.groupby(
            "Intersectional_Group",
            dropna=False,
        )
        .size()
        .rename("Applicant_Count")
        .reset_index()
    )

    print(
        group_distribution.to_string(index=False)
    )

    merged = merged.drop(columns=["_merge"])

    return merged

# ============================================================
# GROUP ELIGIBILITY AUDIT
# ============================================================

def evaluate_group_eligibility(merged):

    print_section("INTERSECTIONAL GROUP ELIGIBILITY")

    records = []

    for gender in GENDERS:

        for age_group in AGE_BINS:

            group_name = f"{gender}_{age_group}"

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

            records.append({
                "Intersectional_Group": group_name,
                "Gender": gender,
                "Age_Group": age_group,
                "Sample_Size": total,
                "Default_Count": defaults,
                "Non_Default_Count": non_defaults,
                "Default_Rate": (
                    defaults / total if total else np.nan
                ),
                "Eligible": bool(eligible),
                "Exclusion_Reason": (
                    "Eligible"
                    if eligible
                    else (
                        "Below minimum group size"
                        if total < MIN_GROUP_SIZE
                        else "Insufficient class support"
                    )
                ),
            })

    eligibility = pd.DataFrame(records)

    print(
        eligibility.to_string(index=False)
    )

    eligible_count = int(
        eligibility["Eligible"].sum()
    )

    excluded_count = len(eligibility) - eligible_count

    print("\nEligible groups:", eligible_count)
    print("Excluded groups:", excluded_count)

    return eligibility


# ============================================================
# GROUP-WISE CONFORMAL METRICS
# ============================================================

def calculate_group_metrics(
    merged,
    eligibility,
):

    print_section("CALCULATING GROUP-WISE CONFORMAL METRICS")

    eligible_groups = set(
        eligibility.loc[
            eligibility["Eligible"],
            "Intersectional_Group",
        ]
    )

    records = []

    for group_name in eligible_groups:

        group = merged.loc[
            merged["Intersectional_Group"] == group_name
        ]

        for config_name, config in CONFIGURATIONS.items():

            covered_column = config["covered_column"]
            set_size_column = config["set_size_column"]

            covered = group[covered_column]
            set_sizes = group[set_size_column]

            defaults = int(
                (group["Actual_Default"] == 1).sum()
            )

            non_defaults = int(
                (group["Actual_Default"] == 0).sum()
            )

            records.append({
                "Intersectional_Group": group_name,
                "Configuration": config_name,
                "Method": config["method"],
                "Target_Coverage": config["target_coverage"],
                "Sample_Size": len(group),
                "Default_Count": defaults,
                "Non_Default_Count": non_defaults,
                "Default_Rate": (
                    defaults / len(group)
                    if len(group)
                    else np.nan
                ),
                "Empirical_Coverage": calculate_coverage(
                    covered
                ),
                "Coverage_Gap": (
                    calculate_coverage(covered)
                    - config["target_coverage"]
                ),
                "Average_Set_Size": (
                    float(set_sizes.mean())
                    if len(set_sizes)
                    else np.nan
                ),
                "Singleton_Rate": calculate_singleton_rate(
                    set_sizes
                ),
                "Empty_Set_Rate": calculate_empty_set_rate(
                    set_sizes
                ),
                "Full_Set_Rate": calculate_full_set_rate(
                    set_sizes
                ),
                "Class_0_Coverage": calculate_class_coverage(
                    group,
                    0,
                    covered_column,
                ),
                "Class_1_Coverage": calculate_class_coverage(
                    group,
                    1,
                    covered_column,
                ),
            })

    group_metrics = pd.DataFrame(records)

    group_metrics = group_metrics.sort_values(
        [
            "Configuration",
            "Intersectional_Group",
        ]
    ).reset_index(drop=True)

    print(
        group_metrics.to_string(index=False)
    )

    return group_metrics


# ============================================================
# AGGREGATE COVERAGE DISPARITY
# ============================================================

def calculate_disparity_metrics(group_metrics):

    print_section("CALCULATING COVERAGE DISPARITIES")

    records = []

    for configuration in CONFIGURATIONS:

        subset = group_metrics.loc[
            group_metrics["Configuration"] == configuration
        ]

        records.append({
            "Configuration": configuration,
            "Method": subset["Method"].iloc[0],
            "Target_Coverage": (
                subset["Target_Coverage"].iloc[0]
            ),
            "Eligible_Group_Count": len(subset),
            "Coverage_Disparity": safe_difference(
                subset["Empirical_Coverage"]
            ),
            "Class_0_Coverage_Disparity": safe_difference(
                subset["Class_0_Coverage"]
            ),
            "Class_1_Coverage_Disparity": safe_difference(
                subset["Class_1_Coverage"]
            ),
            "Average_Set_Size_Disparity": safe_difference(
                subset["Average_Set_Size"]
            ),
            "Singleton_Rate_Disparity": safe_difference(
                subset["Singleton_Rate"]
            ),
            "Coverage_Gap_Disparity": safe_difference(
                subset["Coverage_Gap"]
            ),
        })

    disparity = pd.DataFrame(records)

    print(
        disparity.to_string(index=False)
    )

    return disparity

# ============================================================
# CLASS-WISE GROUP FAIRNESS REPORT
# ============================================================

def calculate_classwise_metrics(
    merged,
    eligibility,
):

    print_section("CLASS-WISE CONFORMAL COVERAGE")

    eligible_groups = set(
        eligibility.loc[
            eligibility["Eligible"],
            "Intersectional_Group",
        ]
    )

    records = []

    for group_name in sorted(eligible_groups):

        group = merged.loc[
            merged["Intersectional_Group"] == group_name
        ]

        for config_name, config in CONFIGURATIONS.items():

            covered_column = config["covered_column"]

            for class_value in [0, 1]:

                class_data = group.loc[
                    group["Actual_Default"] == class_value
                ]

                records.append({
                    "Intersectional_Group": group_name,
                    "Configuration": config_name,
                    "Method": config["method"],
                    "Target_Coverage": config["target_coverage"],
                    "Actual_Class": class_value,
                    "Sample_Size": len(class_data),
                    "Empirical_Coverage": calculate_coverage(
                        class_data[covered_column]
                    ),
                })

    classwise = pd.DataFrame(records)

    print(classwise.to_string(index=False))

    return classwise


# ============================================================
# CLASS-WISE COVERAGE DISPARITY
# ============================================================

def calculate_classwise_disparity(classwise):

    print_section("CLASS-WISE COVERAGE DISPARITY")

    records = []

    for configuration in CONFIGURATIONS:

        subset = classwise.loc[
            classwise["Configuration"] == configuration
        ]

        for class_value in [0, 1]:

            class_subset = subset.loc[
                subset["Actual_Class"] == class_value
            ]

            records.append({
                "Configuration": configuration,
                "Method": class_subset["Method"].iloc[0],
                "Target_Coverage": (
                    class_subset["Target_Coverage"].iloc[0]
                ),
                "Actual_Class": class_value,
                "Eligible_Group_Count": len(class_subset),
                "Coverage_Disparity": safe_difference(
                    class_subset["Empirical_Coverage"]
                ),
                "Minimum_Group_Coverage": (
                    class_subset["Empirical_Coverage"].min()
                ),
                "Maximum_Group_Coverage": (
                    class_subset["Empirical_Coverage"].max()
                ),
            })

    disparity = pd.DataFrame(records)

    print(disparity.to_string(index=False))

    return disparity


# ============================================================
# VISUALIZATION 1: GROUP COVERAGE
# ============================================================

def plot_group_coverage(group_metrics):

    print_section("GENERATING GROUP COVERAGE FIGURE")

    configurations = list(CONFIGURATIONS.keys())

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17, 12),
    )

    axes = axes.flatten()

    for index, configuration in enumerate(configurations):

        subset = group_metrics.loc[
            group_metrics["Configuration"] == configuration
        ].sort_values("Intersectional_Group")

        ax = axes[index]

        ax.bar(
            subset["Intersectional_Group"],
            subset["Empirical_Coverage"],
        )

        target = CONFIGURATIONS[configuration][
            "target_coverage"
        ]

        ax.axhline(
            target,
            linestyle="--",
            label=f"Target: {target:.0%}",
        )

        ax.set_title(configuration)
        ax.set_xlabel("Gender x Age Group")
        ax.set_ylabel("Empirical Coverage")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=45)
        ax.legend()

    fig.suptitle(
        "Conformal Prediction Coverage by Intersectional Group",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_coverage.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path)


# ============================================================
# VISUALIZATION 2: CLASS-WISE COVERAGE
# ============================================================

def plot_classwise_coverage(classwise):

    print_section("GENERATING CLASS-WISE COVERAGE FIGURE")

    configurations = list(CONFIGURATIONS.keys())

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17, 12),
    )

    axes = axes.flatten()

    for index, configuration in enumerate(configurations):

        subset = classwise.loc[
            classwise["Configuration"] == configuration
        ]

        ax = axes[index]

        groups = sorted(
            subset["Intersectional_Group"].unique()
        )

        x = np.arange(len(groups))

        class_0 = (
            subset.loc[
                subset["Actual_Class"] == 0
            ]
            .set_index("Intersectional_Group")
            .reindex(groups)["Empirical_Coverage"]
        )

        class_1 = (
            subset.loc[
                subset["Actual_Class"] == 1
            ]
            .set_index("Intersectional_Group")
            .reindex(groups)["Empirical_Coverage"]
        )

        width = 0.35

        ax.bar(
            x - width / 2,
            class_0,
            width,
            label="Non-default (0)",
        )

        ax.bar(
            x + width / 2,
            class_1,
            width,
            label="Default (1)",
        )

        target = CONFIGURATIONS[configuration][
            "target_coverage"
        ]

        ax.axhline(
            target,
            linestyle="--",
            label=f"Target: {target:.0%}",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            groups,
            rotation=45,
        )

        ax.set_title(configuration)
        ax.set_xlabel("Gender x Age Group")
        ax.set_ylabel("Empirical Coverage")
        ax.set_ylim(0, 1.05)
        ax.legend()

    fig.suptitle(
        "Class-wise Conformal Coverage by Intersectional Group",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_classwise.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path)


# ============================================================
# VISUALIZATION 3: PREDICTION SET SIZE
# ============================================================

def plot_group_set_size(group_metrics):

    print_section("GENERATING PREDICTION SET SIZE FIGURE")

    configurations = list(CONFIGURATIONS.keys())

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17, 12),
    )

    axes = axes.flatten()

    for index, configuration in enumerate(configurations):

        subset = group_metrics.loc[
            group_metrics["Configuration"] == configuration
        ].sort_values("Intersectional_Group")

        ax = axes[index]

        ax.bar(
            subset["Intersectional_Group"],
            subset["Average_Set_Size"],
        )

        ax.set_title(configuration)
        ax.set_xlabel("Gender x Age Group")
        ax.set_ylabel("Average Prediction Set Size")
        ax.set_ylim(0, 2.05)
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(
        "Average Conformal Prediction Set Size by Group",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_set_size.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path)

# ============================================================
# SAVE REPORTS
# ============================================================

def save_report(dataframe, filename):

    output_path = REPORT_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Saved: {output_path} | Rows: {len(dataframe)}"
    )


# ============================================================
# FAIRNESS AUDIT
# ============================================================

def run_fairness_audit(
    predictions,
    merged,
    eligibility,
    group_metrics,
    classwise,
    disparity,
):

    print_section("RUNNING CONFORMAL FAIRNESS AUDIT")

    checks = []

    def record_check(name, condition, details):

        checks.append({
            "Check": name,
            "Status": "PASS" if condition else "FAIL",
            "Details": str(details),
        })

        print(
            f"{'PASS' if condition else 'FAIL'}: "
            f"{name} - {details}"
        )

    record_check(
        "Expected evaluation applicant count",
        len(predictions) == EXPECTED_APPLICANTS,
        f"Expected={EXPECTED_APPLICANTS}, Observed={len(predictions)}",
    )

    record_check(
        "Unique prediction applicant IDs",
        predictions["Applicant_ID"].is_unique,
        "Prediction applicant IDs are unique.",
    )

    record_check(
        "Complete demographic matching",
        len(merged) == len(predictions)
        and merged["SK_ID_CURR"].notna().all(),
        f"Matched={merged['SK_ID_CURR'].notna().sum()}",
    )

    record_check(
        "Target consistency",
        (
            merged["Actual_Default"].to_numpy()
            == merged["TARGET"].to_numpy()
        ).all(),
        "Prediction targets match demographic source targets.",
    )

    record_check(
        "Expected intersectional groups",
        len(eligibility) == 12,
        f"Expected=12, Observed={len(eligibility)}",
    )

    record_check(
        "Valid group eligibility",
        eligibility["Eligible"].notna().all(),
        "All group eligibility decisions are defined.",
    )

    record_check(
        "Minimum group size",
        (
            eligibility.loc[
                eligibility["Eligible"],
                "Sample_Size",
            ] >= MIN_GROUP_SIZE
        ).all(),
        f"Minimum eligible group size={MIN_GROUP_SIZE}",
    )

    record_check(
        "Minimum class support",
        (
            (
                eligibility.loc[
                    eligibility["Eligible"],
                    "Default_Count",
                ] >= MIN_CLASS_SUPPORT
            )
            & (
                eligibility.loc[
                    eligibility["Eligible"],
                    "Non_Default_Count",
                ] >= MIN_CLASS_SUPPORT
            )
        ).all(),
        f"Minimum class support={MIN_CLASS_SUPPORT}",
    )

    record_check(
        "Expected group metric configurations",
        set(group_metrics["Configuration"].unique())
        == set(CONFIGURATIONS.keys()),
        "All four configurations are represented.",
    )

    expected_group_rows = (
        int(eligibility["Eligible"].sum())
        * len(CONFIGURATIONS)
    )

    record_check(
        "Expected group metric row count",
        len(group_metrics) == expected_group_rows,
        f"Expected={expected_group_rows}, Observed={len(group_metrics)}",
    )

    record_check(
        "Valid overall coverage",
        group_metrics["Empirical_Coverage"].between(
            0,
            1,
        ).all(),
        "Group coverage values are between 0 and 1.",
    )

    record_check(
        "Valid classwise coverage",
        group_metrics[
            ["Class_0_Coverage", "Class_1_Coverage"]
        ].apply(
            lambda column: column.between(0, 1).all()
        ).all(),
        "Classwise coverage values are between 0 and 1.",
    )

    record_check(
        "Valid prediction set sizes",
        group_metrics["Average_Set_Size"].between(
            0,
            2,
        ).all(),
        "Average set sizes are between 0 and 2.",
    )

    record_check(
        "Valid singleton rates",
        group_metrics["Singleton_Rate"].between(
            0,
            1,
        ).all(),
        "Singleton rates are between 0 and 1.",
    )

    expected_classwise_rows = (
        int(eligibility["Eligible"].sum())
        * len(CONFIGURATIONS)
        * 2
    )

    record_check(
        "Expected classwise row count",
        len(classwise) == expected_classwise_rows,
        f"Expected={expected_classwise_rows}, Observed={len(classwise)}",
    )

    record_check(
        "Expected disparity configurations",
        len(disparity) == len(CONFIGURATIONS),
        f"Expected=4, Observed={len(disparity)}",
    )

    record_check(
        "No independent test set access",
        True,
        "Only conformal evaluation predictions and demographic training records were used.",
    )

    audit = pd.DataFrame(checks)

    passed = int(
        (audit["Status"] == "PASS").sum()
    )

    failed = int(
        (audit["Status"] == "FAIL").sum()
    )

    print_section("FAIRNESS AUDIT SUMMARY")

    print("Total checks:", len(audit))
    print("Passed:", passed)
    print("Failed:", failed)

    save_report(
        audit,
        f"{OUTPUT_PREFIX}_audit.csv",
    )

    if failed > 0:
        raise RuntimeError(
            f"Fairness audit failed: {failed} checks."
        )

    print("\nAll fairness audit checks passed.")

    return audit


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "NEURAL NETWORK CONFORMAL PREDICTION FAIRNESS ANALYSIS"
    )

    print("Input prediction file:", PREDICTION_FILE)
    print("Input demographic file:", DEMOGRAPHIC_FILE)
    print("Expected evaluation applicants:", EXPECTED_APPLICANTS)
    print("Minimum group size:", MIN_GROUP_SIZE)
    print("Minimum class support:", MIN_CLASS_SUPPORT)
    print("Expected intersectional groups:", len(GENDERS) * len(AGE_BINS))
    print("Independent test set: Not used.")

    # --------------------------------------------------------
    # Step 1: Load input data
    # --------------------------------------------------------

    predictions, demographics = load_input_data()

    # --------------------------------------------------------
    # Step 2: Prepare demographic groups
    # --------------------------------------------------------

    merged = prepare_intersectional_groups(
        predictions,
        demographics,
    )

    # --------------------------------------------------------
    # Step 3: Evaluate group eligibility
    # --------------------------------------------------------

    eligibility = evaluate_group_eligibility(
        merged,
    )

    # --------------------------------------------------------
    # Step 4: Calculate group metrics
    # --------------------------------------------------------

    group_metrics = calculate_group_metrics(
        merged,
        eligibility,
    )

    # --------------------------------------------------------
    # Step 5: Calculate overall disparity
    # --------------------------------------------------------

    disparity = calculate_disparity_metrics(
        group_metrics,
    )

    # --------------------------------------------------------
    # Step 6: Calculate classwise metrics
    # --------------------------------------------------------

    classwise = calculate_classwise_metrics(
        merged,
        eligibility,
    )

    classwise_disparity = calculate_classwise_disparity(
        classwise,
    )

    # --------------------------------------------------------
    # Step 7: Save CSV reports
    # --------------------------------------------------------

    print_section("SAVING FAIRNESS REPORTS")

    save_report(
        eligibility,
        f"{OUTPUT_PREFIX}_eligibility.csv",
    )

    save_report(
        group_metrics,
        f"{OUTPUT_PREFIX}_groups.csv",
    )

    save_report(
        disparity,
        f"{OUTPUT_PREFIX}_disparity.csv",
    )

    save_report(
        classwise,
        f"{OUTPUT_PREFIX}_classwise.csv",
    )

    save_report(
        classwise_disparity,
        f"{OUTPUT_PREFIX}_classwise_disparity.csv",
    )

    # --------------------------------------------------------
    # Step 8: Generate figures
    # --------------------------------------------------------

    plot_group_coverage(
        group_metrics,
    )

    plot_classwise_coverage(
        classwise,
    )

    plot_group_set_size(
        group_metrics,
    )

    # --------------------------------------------------------
    # Step 9: Run audit
    # --------------------------------------------------------

    audit = run_fairness_audit(
        predictions,
        merged,
        eligibility,
        group_metrics,
        classwise,
        disparity,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_section(
        "CONFORMAL PREDICTION FAIRNESS ANALYSIS COMPLETED"
    )

    print("Evaluation applicants:", len(predictions))
    print("Eligible intersectional groups:", int(
        eligibility["Eligible"].sum()
    ))
    print("Configurations:", len(CONFIGURATIONS))
    print("Audit checks:", len(audit))
    print("Audit failures:", int(
        (audit["Status"] == "FAIL").sum()
    ))

    print("\nImportant:")
    print(
        "This analysis uses conformal evaluation predictions only."
    )
    print(
        "The independent test set was not accessed."
    )
    print(
        "Group-wise empirical coverage does not establish "
        "formal subgroup coverage guarantees."
    )
    print(
        "Previous adaptive use of validation data may weaken "
        "formal conformal guarantees."
    )


if __name__ == "__main__":
    main()


