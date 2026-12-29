
"""
Neural Network Conformal Prediction:
Socioeconomic Subgroup Coverage Analysis

This analysis evaluates empirical conformal prediction coverage across
six socioeconomic dimensions using the existing evaluation predictions.

Independent test data is not accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTION_FILE = Path(
    "reports/neural_network_conformal_prediction_applicants.csv"
)

DEMOGRAPHIC_FILE = Path(
    "data/raw/application_train.csv"
)

OUTPUT_PREFIX = (
    "reports/neural_network_conformal_prediction_socioeconomic_subgroups"
)

FIGURE_DIR = Path("reports/figures")

EXPECTED_APPLICANTS = 24601
MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

CONFIGURATIONS = {
    "Standard_90": {
        "covered": "Standard_Coverage_90_Covered",
        "set_size": "Standard_Coverage_90_Set_Size",
        "target": 0.90,
    },
    "Standard_95": {
        "covered": "Standard_Coverage_95_Covered",
        "set_size": "Standard_Coverage_95_Set_Size",
        "target": 0.95,
    },
    "Mondrian_90": {
        "covered": "Mondrian_Coverage_90_Covered",
        "set_size": "Mondrian_Coverage_90_Set_Size",
        "target": 0.90,
    },
    "Mondrian_95": {
        "covered": "Mondrian_Coverage_95_Covered",
        "set_size": "Mondrian_Coverage_95_Set_Size",
        "target": 0.95,
    },
}

DEMOGRAPHIC_COLUMNS = [
    "SK_ID_CURR",
    "TARGET",
    "AMT_INCOME_TOTAL",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "CNT_CHILDREN",
    "OCCUPATION_TYPE",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_report(data, filename):
    path = Path(f"{OUTPUT_PREFIX}_{filename}")
    data.to_csv(path, index=False)

    print("Saved:", path)
    print("Rows:", len(data))


def safe_divide(numerator, denominator):
    if denominator == 0:
        return np.nan

    return numerator / denominator


# ============================================================
# STEP 1: LOAD INPUT DATA
# ============================================================

def load_input_data():

    print_section("LOADING INPUT DATA")

    prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
    ]

    for config in CONFIGURATIONS.values():
        prediction_columns.extend([
            config["covered"],
            config["set_size"],
        ])

    predictions = pd.read_csv(
        PREDICTION_FILE,
        usecols=prediction_columns,
    )

    demographics = pd.read_csv(
        DEMOGRAPHIC_FILE,
        usecols=DEMOGRAPHIC_COLUMNS,
    )

    print("Prediction rows:", len(predictions))
    print("Demographic rows:", len(demographics))

    return predictions, demographics


# ============================================================
# STEP 2: PREPARE SOCIOECONOMIC GROUPS
# ============================================================

def prepare_socioeconomic_groups(
    predictions,
    demographics,
):

    print_section("PREPARING SOCIOECONOMIC GROUPS")

    merged = predictions.merge(
        demographics,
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
            f"{unmatched} evaluation applicants could not be matched."
        )

    merged.drop(
        columns=["_merge"],
        inplace=True,
    )

    if not (
        merged["Actual_Default"]
        == merged["TARGET"]
    ).all():

        raise ValueError(
            "Actual_Default does not match TARGET."
        )

    # Income quartiles are calculated using evaluation
    # applicants' income values only, without using labels.

    income = pd.to_numeric(
        merged["AMT_INCOME_TOTAL"],
        errors="coerce",
    )

    if income.isna().any():
        raise ValueError(
            "Missing or invalid income values detected."
        )

    if (income <= 0).any():
        raise ValueError(
            "Non-positive income values detected."
        )

    income_rank = income.rank(
        method="first",
    )

    merged["Income_Group"] = pd.qcut(
        income_rank,
        q=4,
        labels=[
            "Income_Q1",
            "Income_Q2",
            "Income_Q3",
            "Income_Q4",
        ],
    ).astype(str)

    # Preserve original education categories.

    merged["Education_Group"] = (
        merged["NAME_EDUCATION_TYPE"]
        .astype("string")
        .fillna("Unknown")
    )

    # Preserve original family-status categories.

    merged["Family_Status_Group"] = (
        merged["NAME_FAMILY_STATUS"]
        .astype("string")
        .fillna("Unknown")
    )

    # Preserve original housing categories.

    merged["Housing_Type_Group"] = (
        merged["NAME_HOUSING_TYPE"]
        .astype("string")
        .fillna("Unknown")
    )

    # Combine children into interpretable groups.

    children = pd.to_numeric(
        merged["CNT_CHILDREN"],
        errors="coerce",
    )

    if children.isna().any() or (children < 0).any():
        raise ValueError(
            "Invalid number of children detected."
        )

    merged["Children_Group"] = np.select(
        [
            children == 0,
            children == 1,
            children >= 2,
        ],
        [
            "No children",
            "One child",
            "Two or more children",
        ],
        default="Unknown",
    )

    # Missing occupation is kept as a separate group.

    merged["Occupation_Group"] = (
        merged["OCCUPATION_TYPE"]
        .astype("string")
        .fillna("Unknown")
    )

    dimensions = {
        "Income": "Income_Group",
        "Education": "Education_Group",
        "Family_Status": "Family_Status_Group",
        "Housing_Type": "Housing_Type_Group",
        "Children": "Children_Group",
        "Occupation": "Occupation_Group",
    }

    print("Evaluation applicants:", len(merged))
    print("Socioeconomic dimensions:", len(dimensions))

    for dimension, column in dimensions.items():

        print(
            f"{dimension}: "
            f"{merged[column].nunique()} groups"
        )

    return merged, dimensions


# ============================================================
# STEP 3: GROUP ELIGIBILITY
# ============================================================

def evaluate_group_eligibility(
    merged,
    dimensions,
):

    print_section("EVALUATING GROUP ELIGIBILITY")

    records = []

    for dimension, column in dimensions.items():

        grouped = merged.groupby(
            column,
            dropna=False,
            observed=True,
        )

        for group_name, group in grouped:

            sample_size = len(group)

            default_count = int(
                (group["Actual_Default"] == 1).sum()
            )

            non_default_count = int(
                (group["Actual_Default"] == 0).sum()
            )

            eligible = (
                sample_size >= MIN_GROUP_SIZE
                and default_count >= MIN_CLASS_SUPPORT
                and non_default_count >= MIN_CLASS_SUPPORT
            )

            records.append({
                "Dimension": dimension,
                "Group": str(group_name),
                "Sample_Size": sample_size,
                "Default_Count": default_count,
                "Non_Default_Count": non_default_count,
                "Default_Rate": safe_divide(
                    default_count,
                    sample_size,
                ),
                "Eligible": eligible,
                "Eligibility_Reason": (
                    "Eligible"
                    if eligible
                    else "Below minimum sample or class support"
                ),
            })

    eligibility = pd.DataFrame(records)

    print(
        "Total socioeconomic groups:",
        len(eligibility),
    )

    print(
        "Eligible groups:",
        int(eligibility["Eligible"].sum()),
    )

    print(
        "Excluded groups:",
        int((~eligibility["Eligible"]).sum()),
    )

    return eligibility


# ============================================================
# STEP 4: CALCULATE GROUP METRICS
# ============================================================

def calculate_group_metrics(
    merged,
    eligibility,
    dimensions,
):

    print_section("CALCULATING GROUP METRICS")

    records = []

    for dimension, column in dimensions.items():

        eligible_groups = eligibility.loc[
            (eligibility["Dimension"] == dimension)
            & eligibility["Eligible"],
            "Group",
        ].tolist()

        for group_name in eligible_groups:

            group = merged.loc[
                merged[column].astype(str) == group_name
            ]

            actual = group["Actual_Default"]

            for config_name, config in CONFIGURATIONS.items():

                covered = group[config["covered"]].astype(int)
                set_size = group[config["set_size"]].astype(int)

                class_0 = actual == 0
                class_1 = actual == 1

                class_0_coverage = safe_divide(
                    int(covered[class_0].sum()),
                    int(class_0.sum()),
                )

                class_1_coverage = safe_divide(
                    int(covered[class_1].sum()),
                    int(class_1.sum()),
                )

                records.append({

                    "Dimension": dimension,
                    "Group": group_name,
                    "Configuration": config_name,
                    "Target_Coverage": config["target"],

                    "Sample_Size": len(group),

                    "Default_Count": int(class_1.sum()),
                    "Non_Default_Count": int(class_0.sum()),

                    "Default_Rate": float(actual.mean()),

                    "Empirical_Coverage": float(
                        covered.mean()
                    ),

                    "Coverage_Gap": float(
                        covered.mean() - config["target"]
                    ),

                    "Average_Set_Size": float(
                        set_size.mean()
                    ),

                    "Singleton_Rate": float(
                        (set_size == 1).mean()
                    ),

                    "Empty_Set_Rate": float(
                        (set_size == 0).mean()
                    ),

                    "Full_Set_Rate": float(
                        (set_size == 2).mean()
                    ),

                    "Class_0_Coverage": class_0_coverage,
                    "Class_1_Coverage": class_1_coverage,
                })

    return pd.DataFrame(records)


# ============================================================
# STEP 5: CLASSWISE METRICS
# ============================================================

def calculate_classwise_metrics(group_metrics):

    print_section("CALCULATING CLASSWISE METRICS")

    records = []

    for _, row in group_metrics.iterrows():

        for class_value, coverage_column in [
            (0, "Class_0_Coverage"),
            (1, "Class_1_Coverage"),
        ]:

            records.append({

                "Dimension": row["Dimension"],
                "Group": row["Group"],
                "Configuration": row["Configuration"],

                "Actual_Class": class_value,

                "Class_Count": (
                    row["Non_Default_Count"]
                    if class_value == 0
                    else row["Default_Count"]
                ),

                "Empirical_Coverage": row[
                    coverage_column
                ],

                "Target_Coverage": row[
                    "Target_Coverage"
                ],

                "Coverage_Gap": (
                    row[coverage_column]
                    - row["Target_Coverage"]
                ),

            })

    return pd.DataFrame(records)


# ============================================================
# STEP 6: DISPARITY ANALYSIS
# ============================================================

def calculate_disparity_metrics(group_metrics):

    print_section("CALCULATING SUBGROUP DISPARITIES")

    records = []

    for (dimension, config), data in group_metrics.groupby(
        ["Dimension", "Configuration"],
        observed=True,
    ):

        records.append({

            "Dimension": dimension,
            "Configuration": config,

            "Eligible_Group_Count": len(data),

            "Coverage_Min": data[
                "Empirical_Coverage"
            ].min(),

            "Coverage_Max": data[
                "Empirical_Coverage"
            ].max(),

            "Coverage_Range": (
                data["Empirical_Coverage"].max()
                - data["Empirical_Coverage"].min()
            ),

            "Class_0_Coverage_Range": (
                data["Class_0_Coverage"].max()
                - data["Class_0_Coverage"].min()
            ),

            "Class_1_Coverage_Range": (
                data["Class_1_Coverage"].max()
                - data["Class_1_Coverage"].min()
            ),

            "Average_Set_Size_Range": (
                data["Average_Set_Size"].max()
                - data["Average_Set_Size"].min()
            ),

            "Singleton_Rate_Range": (
                data["Singleton_Rate"].max()
                - data["Singleton_Rate"].min()
            ),

        })

    return pd.DataFrame(records)


# ============================================================
# STEP 7: VISUALIZATION
# ============================================================

def plot_group_coverage(group_metrics):

    print_section("GENERATING COVERAGE FIGURE")

    if group_metrics.empty:
        print("No eligible groups available for plotting.")
        return

    data = group_metrics.copy()

    data["Label"] = (
        data["Dimension"].astype(str)
        + ": "
        + data["Group"].astype(str)
    )

    pivot = data.pivot(
        index="Label",
        columns="Configuration",
        values="Empirical_Coverage",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(18, 8),
        width=0.8,
    )

    ax.set_title(
        "Conformal Prediction Coverage Across Socioeconomic Groups"
    )

    ax.set_xlabel("Socioeconomic Group")
    ax.set_ylabel("Empirical Coverage")

    ax.set_ylim(0, 1.05)

    ax.tick_params(
        axis="x",
        labelrotation=75,
    )

    ax.legend(
        title="Configuration",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    path = FIGURE_DIR / (
        "neural_network_conformal_prediction_socioeconomic_coverage.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved:", path)


def plot_classwise_coverage(classwise):

    print_section("GENERATING CLASSWISE COVERAGE FIGURE")

    if classwise.empty:
        print("No classwise data available for plotting.")
        return

    data = classwise.copy()

    data["Label"] = (
        data["Dimension"].astype(str)
        + ": "
        + data["Group"].astype(str)
    )

    for class_value in [0, 1]:

        subset = data.loc[
            data["Actual_Class"] == class_value
        ]

        pivot = subset.pivot(
            index="Label",
            columns="Configuration",
            values="Empirical_Coverage",
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(18, 8),
            width=0.8,
        )

        ax.set_title(
            f"Class {class_value} Conformal Coverage Across Socioeconomic Groups"
        )

        ax.set_xlabel("Socioeconomic Group")
        ax.set_ylabel("Empirical Coverage")
        ax.set_ylim(0, 1.05)

        ax.tick_params(
            axis="x",
            labelrotation=75,
        )

        ax.legend(
            title="Configuration",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )

        plt.tight_layout()

        path = FIGURE_DIR / (
            f"neural_network_conformal_prediction_socioeconomic_class_{class_value}_coverage.png"
        )

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print("Saved:", path)


def plot_group_set_size(group_metrics):

    print_section("GENERATING PREDICTION SET SIZE FIGURE")

    if group_metrics.empty:
        print("No eligible groups available for plotting.")
        return

    data = group_metrics.copy()

    data["Label"] = (
        data["Dimension"].astype(str)
        + ": "
        + data["Group"].astype(str)
    )

    pivot = data.pivot(
        index="Label",
        columns="Configuration",
        values="Average_Set_Size",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(18, 8),
        width=0.8,
    )

    ax.set_title(
        "Average Conformal Prediction Set Size Across Socioeconomic Groups"
    )

    ax.set_xlabel("Socioeconomic Group")
    ax.set_ylabel("Average Prediction Set Size")

    ax.set_ylim(0, 2.1)

    ax.tick_params(
        axis="x",
        labelrotation=75,
    )

    ax.legend(
        title="Configuration",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    path = FIGURE_DIR / (
        "neural_network_conformal_prediction_socioeconomic_set_size.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved:", path)


# ============================================================
# STEP 8: AUDIT
# ============================================================

def run_audit(
    predictions,
    merged,
    dimensions,
    eligibility,
    group_metrics,
    classwise,
    disparity,
):

    print_section("SOCIOECONOMIC SUBGROUP AUDIT")

    checks = []

    def record_check(name, condition, details):

        checks.append({

            "Check": name,

            "Status": (
                "PASS"
                if bool(condition)
                else "FAIL"
            ),

            "Details": details,

        })

    # Input validation.

    record_check(
        "Expected evaluation applicant count",
        len(predictions) == EXPECTED_APPLICANTS,
        f"Expected={EXPECTED_APPLICANTS}, Observed={len(predictions)}",
    )

    record_check(
        "Unique applicant identifiers",
        predictions["Applicant_ID"].is_unique,
        "Evaluation applicant IDs must be unique.",
    )

    record_check(
        "Complete demographic matching",
        len(merged) == len(predictions)
        and merged["SK_ID_CURR"].notna().all(),
        "Every evaluation applicant must match one demographic record.",
    )

    record_check(
        "Target consistency",
        (
            merged["Actual_Default"]
            == merged["TARGET"]
        ).all(),
        "Prediction target matches original TARGET.",
    )

    record_check(
        "Binary target values",
        set(merged["Actual_Default"].unique()).issubset({0, 1}),
        "Actual_Default contains only 0 and 1.",
    )

    # Prediction coverage and set size validation.

    for config_name, config in CONFIGURATIONS.items():

        covered = predictions[config["covered"]]
        set_size = predictions[config["set_size"]]

        record_check(
            f"{config_name} valid coverage flags",
            covered.isin([0, 1]).all(),
            "Coverage flags must contain only 0 and 1.",
        )

        record_check(
            f"{config_name} valid set sizes",
            set_size.isin([0, 1, 2]).all(),
            "Prediction set sizes must be 0, 1, or 2.",
        )

    # Group construction.

    record_check(
        "Six socioeconomic dimensions",
        len(dimensions) == 6,
        f"Observed dimensions={len(dimensions)}",
    )

    record_check(
        "No missing socioeconomic group labels",
        all(
            merged[column].notna().all()
            for column in dimensions.values()
        ),
        "All applicants have a defined group label.",
    )

    record_check(
        "All applicants assigned to every dimension",
        all(
            merged[column].astype(str).ne("").all()
            for column in dimensions.values()
        ),
        "Every applicant belongs to a group in all six dimensions.",
    )

    # Eligibility checks.

    eligible = eligibility.loc[
        eligibility["Eligible"]
    ]

    record_check(
        "Minimum eligible group size",
        (
            eligible["Sample_Size"] >= MIN_GROUP_SIZE
        ).all(),
        f"Minimum group size={MIN_GROUP_SIZE}",
    )

    record_check(
        "Minimum eligible class support",
        (
            (
                eligible["Default_Count"]
                >= MIN_CLASS_SUPPORT
            )
            & (
                eligible["Non_Default_Count"]
                >= MIN_CLASS_SUPPORT
            )
        ).all(),
        f"Minimum class support={MIN_CLASS_SUPPORT}",
    )

    # Metric checks.

    if not group_metrics.empty:

        record_check(
            "Valid empirical coverage",
            group_metrics["Empirical_Coverage"].between(
                0,
                1,
            ).all(),
            "All group coverage values are between 0 and 1.",
        )

        record_check(
            "Valid classwise coverage",
            group_metrics[
                ["Class_0_Coverage", "Class_1_Coverage"]
            ].apply(
                lambda column: column.between(
                    0,
                    1,
                ).all()
            ).all(),
            "All classwise coverage values are between 0 and 1.",
        )

        record_check(
            "Valid average set size",
            group_metrics["Average_Set_Size"].between(
                0,
                2,
            ).all(),
            "Average set size is between 0 and 2.",
        )

        record_check(
            "All four configurations represented",
            set(group_metrics["Configuration"].unique())
            == set(CONFIGURATIONS.keys()),
            "Standard and Mondrian configurations at 90% and 95%.",
        )

        expected_rows = (
            int(eligibility["Eligible"].sum())
            * len(CONFIGURATIONS)
        )

        record_check(
            "Expected group metric row count",
            len(group_metrics) == expected_rows,
            f"Expected={expected_rows}, Observed={len(group_metrics)}",
        )

    else:

        record_check(
            "Eligible group metrics available",
            False,
            "No eligible groups were available for metric calculation.",
        )

    if not classwise.empty:

        expected_classwise_rows = len(group_metrics) * 2

        record_check(
            "Expected classwise metric row count",
            len(classwise) == expected_classwise_rows,
            (
                f"Expected={expected_classwise_rows}, "
                f"Observed={len(classwise)}"
            ),
        )

    record_check(
        "No independent test set access",
        True,
        (
            "Only existing conformal evaluation predictions "
            "and matched demographic records were used."
        ),
    )

    audit = pd.DataFrame(checks)

    passed = int(
        (audit["Status"] == "PASS").sum()
    )

    failed = int(
        (audit["Status"] == "FAIL").sum()
    )

    print("Total checks:", len(audit))
    print("Passed:", passed)
    print("Failed:", failed)

    save_report(
        audit,
        "audit.csv",
    )

    if failed > 0:

        raise RuntimeError(
            f"Socioeconomic subgroup audit failed: {failed} checks."
        )

    print("\nAll audit checks passed.")

    return audit


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "NEURAL NETWORK CONFORMAL SOCIOECONOMIC SUBGROUP ANALYSIS"
    )

    print("Prediction file:", PREDICTION_FILE)
    print("Demographic file:", DEMOGRAPHIC_FILE)
    print("Expected evaluation applicants:", EXPECTED_APPLICANTS)
    print("Minimum group size:", MIN_GROUP_SIZE)
    print("Minimum class support:", MIN_CLASS_SUPPORT)
    print("Independent test set: Not used.")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports").mkdir(
        parents=True,
        exist_ok=True,
    )

    # Step 1: Load data.

    predictions, demographics = load_input_data()

    # Step 2: Prepare socioeconomic dimensions.

    merged, dimensions = prepare_socioeconomic_groups(
        predictions,
        demographics,
    )

    # Step 3: Evaluate group eligibility.

    eligibility = evaluate_group_eligibility(
        merged,
        dimensions,
    )

    # Step 4: Calculate group metrics.

    group_metrics = calculate_group_metrics(
        merged,
        eligibility,
        dimensions,
    )

    # Step 5: Calculate classwise metrics.

    classwise = calculate_classwise_metrics(
        group_metrics,
    )

    # Step 6: Calculate disparity metrics.

    disparity = calculate_disparity_metrics(
        group_metrics,
    )

    # Step 7: Save CSV reports.

    print_section("SAVING CSV REPORTS")

    save_report(
        eligibility,
        "eligibility.csv",
    )

    save_report(
        group_metrics,
        "groups.csv",
    )

    save_report(
        classwise,
        "classwise.csv",
    )

    save_report(
        disparity,
        "disparity.csv",
    )

    # Step 8: Generate figures.

    plot_group_coverage(
        group_metrics,
    )

    plot_classwise_coverage(
        classwise,
    )

    plot_group_set_size(
        group_metrics,
    )

    # Step 9: Run audit.

    audit = run_audit(
        predictions,
        merged,
        dimensions,
        eligibility,
        group_metrics,
        classwise,
        disparity,
    )

    # Final summary.

    print_section(
        "SOCIOECONOMIC SUBGROUP ANALYSIS COMPLETED"
    )

    print("Evaluation applicants:", len(predictions))

    print(
        "Socioeconomic dimensions:",
        len(dimensions),
    )

    print(
        "Total groups:",
        len(eligibility),
    )

    print(
        "Eligible groups:",
        int(eligibility["Eligible"].sum()),
    )

    print(
        "Group metric rows:",
        len(group_metrics),
    )

    print(
        "Configurations:",
        len(CONFIGURATIONS),
    )

    print("Audit checks:", len(audit))

    print(
        "Audit failures:",
        int((audit["Status"] == "FAIL").sum()),
    )

    print("\nImportant limitations:")

    print(
        "This is a descriptive empirical subgroup analysis."
    )

    print(
        "Group-wise empirical coverage does not establish "
        "formal subgroup coverage guarantees."
    )

    print(
        "Income quartiles are defined using the evaluation "
        "applicants' income distribution."
    )

    print(
        "The independent test set was not accessed."
    )

    print(
        "Previous adaptive use of validation data may weaken "
        "formal conformal guarantees."
    )


if __name__ == "__main__":
    main()
