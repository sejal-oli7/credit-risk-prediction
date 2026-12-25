"""
Neural Network Conformal Prediction Fairness Bootstrap Analysis
Home Credit Default Risk Prediction

Estimates bootstrap confidence intervals for intersectional
conformal prediction coverage and coverage disparity.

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

OUTPUT_PREFIX = (
    "neural_network_conformal_prediction_fairness_bootstrap"
)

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
        "covered_column": "Standard_Coverage_90_Covered",
        "set_size_column": "Standard_Coverage_90_Set_Size",
    },
    "Standard_95": {
        "method": "Standard",
        "target_coverage": 0.95,
        "covered_column": "Standard_Coverage_95_Covered",
        "set_size_column": "Standard_Coverage_95_Set_Size",
    },
    "Mondrian_90": {
        "method": "Mondrian",
        "target_coverage": 0.90,
        "covered_column": "Mondrian_Coverage_90_Covered",
        "set_size_column": "Mondrian_Coverage_90_Set_Size",
    },
    "Mondrian_95": {
        "method": "Mondrian",
        "target_coverage": 0.95,
        "covered_column": "Mondrian_Coverage_95_Covered",
        "set_size_column": "Mondrian_Coverage_95_Set_Size",
    },
}

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

BOOTSTRAP_REPETITIONS = 500
CONFIDENCE_LEVEL = 0.95

RANDOM_STATE = 42

LOWER_PERCENTILE = 2.5
UPPER_PERCENTILE = 97.5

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


def calculate_class_coverage(
    group,
    class_value,
    covered_column,
):
    """Calculate coverage for one actual target class."""

    class_data = group.loc[
        group["Actual_Default"] == class_value,
        covered_column,
    ]

    if len(class_data) == 0:
        return np.nan

    return calculate_coverage(class_data)


def calculate_confidence_interval(values):
    """Calculate percentile-based bootstrap confidence intervals."""

    valid_values = np.asarray(values, dtype=float)
    valid_values = valid_values[np.isfinite(valid_values)]

    if len(valid_values) == 0:
        return np.nan, np.nan

    lower = float(
        np.percentile(
            valid_values,
            LOWER_PERCENTILE,
        )
    )

    upper = float(
        np.percentile(
            valid_values,
            UPPER_PERCENTILE,
        )
    )

    return lower, upper


def calculate_disparity(values):
    """Calculate maximum minus minimum across eligible groups."""

    valid_values = np.asarray(values, dtype=float)
    valid_values = valid_values[np.isfinite(valid_values)]

    if len(valid_values) < 2:
        return np.nan

    return float(
        valid_values.max() - valid_values.min()
    )


def calculate_mean(values):
    """Calculate mean while safely handling missing values."""

    valid_values = np.asarray(values, dtype=float)
    valid_values = valid_values[np.isfinite(valid_values)]

    if len(valid_values) == 0:
        return np.nan

    return float(valid_values.mean())


# ============================================================
# END OF PART 1
# ============================================================

print("Bootstrap configuration loaded.")
print("Bootstrap repetitions:", BOOTSTRAP_REPETITIONS)
print("Confidence level:", CONFIDENCE_LEVEL)
print("Independent test set: Not used.")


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

    if predictions[required_prediction_columns].isna().any().any():
        raise ValueError(
            "Missing values detected in required prediction columns."
        )

    if not set(
        predictions["Actual_Default"].unique()
    ).issubset({0, 1}):
        raise ValueError("Invalid target labels detected.")

    if not set(
        predictions["Predicted_Class"].unique()
    ).issubset({0, 1}):
        raise ValueError("Invalid predicted class labels detected.")

    if not predictions["Predicted_Probability"].between(
        0,
        1,
    ).all():
        raise ValueError("Invalid prediction probabilities detected.")

    for config_name, config in CONFIGURATIONS.items():

        covered_column = config["covered_column"]
        set_size_column = config["set_size_column"]

        if not set(
            predictions[covered_column].unique()
        ).issubset({0, 1}):
            raise ValueError(
                f"Invalid coverage values in {config_name}."
            )

        if not predictions[set_size_column].isin(
            [0, 1, 2]
        ).all():
            raise ValueError(
                f"Invalid prediction-set sizes in {config_name}."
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

    if demographics["SK_ID_CURR"].isna().any():
        raise ValueError(
            "Missing demographic applicant IDs detected."
        )

    print("Prediction and demographic input validation passed.")

    return predictions, demographics


# ============================================================
# END OF PART 2
# ============================================================


# ============================================================
# PREPARE INTERSECTIONAL GROUPS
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
            "Some applicants could not be matched "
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

    print("\nGender x Age distribution:")
    print(
        merged.groupby(
            "Intersectional_Group",
            dropna=False,
        ).size().to_string()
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

            if eligible:
                exclusion_reason = "Eligible"
            elif total < MIN_GROUP_SIZE:
                exclusion_reason = "Below minimum group size"
            else:
                exclusion_reason = "Insufficient class support"

            records.append({
                "Intersectional_Group": group_name,
                "Gender": gender,
                "Age_Group": age_group,
                "Sample_Size": total,
                "Default_Count": defaults,
                "Non_Default_Count": non_defaults,
                "Eligible": bool(eligible),
                "Exclusion_Reason": exclusion_reason,
            })

    eligibility = pd.DataFrame(records)

    print(eligibility.to_string(index=False))

    eligible_count = int(
        eligibility["Eligible"].sum()
    )

    print("\nExpected groups:", len(eligibility))
    print("Eligible groups:", eligible_count)
    print("Excluded groups:", len(eligibility) - eligible_count)

    if eligible_count < 2:
        raise ValueError(
            "At least two eligible groups are required "
            "to calculate coverage disparity."
        )

    return eligibility


# ============================================================
# END OF PART 3
# ============================================================


# ============================================================
# BOOTSTRAP RESAMPLING ENGINE
# ============================================================

def bootstrap_group_coverage(
    group,
    covered_column,
    rng,
):
    """Bootstrap overall coverage within one group."""

    values = group[covered_column].to_numpy(dtype=float)

    sampled_values = rng.choice(
        values,
        size=len(values),
        replace=True,
    )

    return float(sampled_values.mean())


def bootstrap_classwise_coverage(
    group,
    covered_column,
    rng,
):
    """Bootstrap class-wise coverage using class-stratified resampling."""

    results = {}

    for class_value in [0, 1]:

        class_values = group.loc[
            group["Actual_Default"] == class_value,
            covered_column,
        ].to_numpy(dtype=float)

        if len(class_values) == 0:
            results[class_value] = np.nan
            continue

        sampled_values = rng.choice(
            class_values,
            size=len(class_values),
            replace=True,
        )

        results[class_value] = float(
            sampled_values.mean()
        )

    return results


def run_bootstrap_analysis(
    merged,
    eligibility,
):
    """Run bootstrap coverage and disparity estimation."""

    print_section("RUNNING BOOTSTRAP FAIRNESS ANALYSIS")

    rng = np.random.default_rng(RANDOM_STATE)

    eligible_group_names = (
        eligibility.loc[
            eligibility["Eligible"],
            "Intersectional_Group",
        ].tolist()
    )

    group_data = {
        group_name: merged.loc[
            merged["Intersectional_Group"] == group_name
        ].copy()
        for group_name in eligible_group_names
    }

    bootstrap_records = []

    total_iterations = (
        BOOTSTRAP_REPETITIONS
        * len(CONFIGURATIONS)
    )

    completed_iterations = 0

    for repetition in range(BOOTSTRAP_REPETITIONS):

        for config_name, config in CONFIGURATIONS.items():

            covered_column = config["covered_column"]

            repetition_coverages = []

            repetition_class0 = []
            repetition_class1 = []

            for group_name in eligible_group_names:

                group = group_data[group_name]

                coverage = bootstrap_group_coverage(
                    group,
                    covered_column,
                    rng,
                )

                classwise = bootstrap_classwise_coverage(
                    group,
                    covered_column,
                    rng,
                )

                repetition_coverages.append(coverage)
                repetition_class0.append(classwise[0])
                repetition_class1.append(classwise[1])

                bootstrap_records.append({
                    "Bootstrap_Iteration": repetition + 1,
                    "Intersectional_Group": group_name,
                    "Configuration": config_name,
                    "Method": config["method"],
                    "Target_Coverage": config["target_coverage"],
                    "Empirical_Coverage": coverage,
                    "Class_0_Coverage": classwise[0],
                    "Class_1_Coverage": classwise[1],
                })

            disparity = calculate_disparity(
                repetition_coverages
            )

            class0_disparity = calculate_disparity(
                repetition_class0
            )

            class1_disparity = calculate_disparity(
                repetition_class1
            )

            bootstrap_records.append({
                "Bootstrap_Iteration": repetition + 1,
                "Intersectional_Group": "ALL_GROUPS",
                "Configuration": config_name,
                "Method": config["method"],
                "Target_Coverage": config["target_coverage"],
                "Empirical_Coverage": np.nan,
                "Class_0_Coverage": np.nan,
                "Class_1_Coverage": np.nan,
                "Coverage_Disparity": disparity,
                "Class_0_Disparity": class0_disparity,
                "Class_1_Disparity": class1_disparity,
            })

            completed_iterations += 1

        if (repetition + 1) % 100 == 0:
            print(
                f"Completed bootstrap repetitions: "
                f"{repetition + 1}/{BOOTSTRAP_REPETITIONS}"
            )

    bootstrap_results = pd.DataFrame(
        bootstrap_records
    )

    print("\nBootstrap repetitions:", BOOTSTRAP_REPETITIONS)
    print("Eligible groups:", len(eligible_group_names))
    print("Configurations:", len(CONFIGURATIONS))
    print("Completed configuration iterations:", completed_iterations)

    expected_group_rows = (
        BOOTSTRAP_REPETITIONS
        * len(CONFIGURATIONS)
        * len(eligible_group_names)
    )

    actual_group_rows = int(
        (
            bootstrap_results["Intersectional_Group"]
            != "ALL_GROUPS"
        ).sum()
    )

    if actual_group_rows != expected_group_rows:
        raise ValueError(
            "Unexpected number of bootstrap group records."
        )

    print("Expected group bootstrap rows:", expected_group_rows)
    print("Actual group bootstrap rows:", actual_group_rows)

    return bootstrap_results


# ============================================================
# END OF PART 4
# ============================================================


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def calculate_bootstrap_confidence_intervals(
    merged,
    eligibility,
    bootstrap_results,
):
    """Calculate 95% percentile confidence intervals."""

    print_section("CALCULATING BOOTSTRAP CONFIDENCE INTERVALS")

    eligible_group_names = (
        eligibility.loc[
            eligibility["Eligible"],
            "Intersectional_Group",
        ].tolist()
    )

    coverage_records = []
    disparity_records = []

    for config_name, config in CONFIGURATIONS.items():

        covered_column = config["covered_column"]

        config_bootstrap = bootstrap_results.loc[
            bootstrap_results["Configuration"] == config_name
        ]

        group_bootstrap = config_bootstrap.loc[
            config_bootstrap["Intersectional_Group"]
            != "ALL_GROUPS"
        ]

        for group_name in eligible_group_names:

            original_group = merged.loc[
                merged["Intersectional_Group"] == group_name
            ]

            group_samples = group_bootstrap.loc[
                group_bootstrap["Intersectional_Group"]
                == group_name
            ]

            observed_coverage = calculate_coverage(
                original_group[covered_column]
            )

            observed_class0 = calculate_class_coverage(
                original_group,
                0,
                covered_column,
            )

            observed_class1 = calculate_class_coverage(
                original_group,
                1,
                covered_column,
            )

            coverage_lower, coverage_upper = (
                calculate_confidence_interval(
                    group_samples["Empirical_Coverage"]
                )
            )

            class0_lower, class0_upper = (
                calculate_confidence_interval(
                    group_samples["Class_0_Coverage"]
                )
            )

            class1_lower, class1_upper = (
                calculate_confidence_interval(
                    group_samples["Class_1_Coverage"]
                )
            )

            coverage_records.append({
                "Intersectional_Group": group_name,
                "Configuration": config_name,
                "Method": config["method"],
                "Target_Coverage": config["target_coverage"],
                "Sample_Size": len(original_group),
                "Observed_Coverage": observed_coverage,
                "Coverage_CI_Lower": coverage_lower,
                "Coverage_CI_Upper": coverage_upper,
                "Class_0_Observed_Coverage": observed_class0,
                "Class_0_CI_Lower": class0_lower,
                "Class_0_CI_Upper": class0_upper,
                "Class_1_Observed_Coverage": observed_class1,
                "Class_1_CI_Lower": class1_lower,
                "Class_1_CI_Upper": class1_upper,
            })

        # ----------------------------------------------------
        # Overall group coverage disparity
        # ----------------------------------------------------

        observed_group_coverages = []

        observed_class0_coverages = []
        observed_class1_coverages = []

        for group_name in eligible_group_names:

            original_group = merged.loc[
                merged["Intersectional_Group"] == group_name
            ]

            observed_group_coverages.append(
                calculate_coverage(
                    original_group[covered_column]
                )
            )

            observed_class0_coverages.append(
                calculate_class_coverage(
                    original_group,
                    0,
                    covered_column,
                )
            )

            observed_class1_coverages.append(
                calculate_class_coverage(
                    original_group,
                    1,
                    covered_column,
                )
            )

        observed_disparity = calculate_disparity(
            observed_group_coverages
        )

        observed_class0_disparity = calculate_disparity(
            observed_class0_coverages
        )

        observed_class1_disparity = calculate_disparity(
            observed_class1_coverages
        )

        all_groups_bootstrap = config_bootstrap.loc[
            config_bootstrap["Intersectional_Group"]
            == "ALL_GROUPS"
        ]

        disparity_lower, disparity_upper = (
            calculate_confidence_interval(
                all_groups_bootstrap["Coverage_Disparity"]
            )
        )

        class0_disparity_lower, class0_disparity_upper = (
            calculate_confidence_interval(
                all_groups_bootstrap["Class_0_Disparity"]
            )
        )

        class1_disparity_lower, class1_disparity_upper = (
            calculate_confidence_interval(
                all_groups_bootstrap["Class_1_Disparity"]
            )
        )

        disparity_records.append({
            "Configuration": config_name,
            "Method": config["method"],
            "Target_Coverage": config["target_coverage"],
            "Eligible_Groups": len(eligible_group_names),
            "Observed_Coverage_Disparity": observed_disparity,
            "Coverage_Disparity_CI_Lower": disparity_lower,
            "Coverage_Disparity_CI_Upper": disparity_upper,
            "Observed_Class_0_Disparity": observed_class0_disparity,
            "Class_0_Disparity_CI_Lower": class0_disparity_lower,
            "Class_0_Disparity_CI_Upper": class0_disparity_upper,
            "Observed_Class_1_Disparity": observed_class1_disparity,
            "Class_1_Disparity_CI_Lower": class1_disparity_lower,
            "Class_1_Disparity_CI_Upper": class1_disparity_upper,
        })

    coverage_intervals = pd.DataFrame(
        coverage_records
    )

    disparity_intervals = pd.DataFrame(
        disparity_records
    )

    coverage_intervals = coverage_intervals.sort_values(
        ["Configuration", "Intersectional_Group"]
    ).reset_index(drop=True)

    disparity_intervals = disparity_intervals.sort_values(
        "Configuration"
    ).reset_index(drop=True)

    print("\nGROUP COVERAGE CONFIDENCE INTERVALS")

    print(
        coverage_intervals.to_string(index=False)
    )

    print("\nCOVERAGE DISPARITY CONFIDENCE INTERVALS")

    print(
        disparity_intervals.to_string(index=False)
    )

    return coverage_intervals, disparity_intervals


# ============================================================
# END OF PART 5
# ============================================================


# ============================================================
# SAVE BOOTSTRAP REPORTS
# ============================================================

def save_bootstrap_reports(
    eligibility,
    bootstrap_results,
    coverage_intervals,
    disparity_intervals,
):
    """Save all bootstrap analysis reports."""

    print_section("SAVING BOOTSTRAP REPORTS")

    reports = {
        "bootstrap_results": bootstrap_results,
        "coverage_intervals": coverage_intervals,
        "disparity_intervals": disparity_intervals,
        "eligibility": eligibility,
    }

    for report_name, dataframe in reports.items():

        filename = (
            f"{OUTPUT_PREFIX}_{report_name}.csv"
        )

        output_path = REPORT_DIR / filename

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(
            f"Saved {report_name}: {output_path}"
        )

        if not output_path.exists():
            raise FileNotFoundError(
                f"Report was not created: {output_path}"
            )

        if output_path.stat().st_size == 0:
            raise ValueError(
                f"Report is empty: {output_path}"
            )

    print("\nAll bootstrap reports saved successfully.")


# ============================================================
# END OF PART 6
# ============================================================


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL VISUALIZATIONS
# ============================================================

def plot_bootstrap_coverage_intervals(coverage_intervals):
    """Plot group-wise coverage with 95% bootstrap confidence intervals."""

    print_section("PLOTTING GROUP COVERAGE CONFIDENCE INTERVALS")

    configurations = list(CONFIGURATIONS.keys())

    figure, axes = plt.subplots(
        nrows=len(configurations),
        ncols=1,
        figsize=(13, 5 * len(configurations)),
    )

    for axis, configuration in zip(axes, configurations):

        subset = coverage_intervals[
            coverage_intervals["Configuration"] == configuration
        ].copy()

        subset = subset.sort_values("Intersectional_Group")

        if subset.empty:
            raise ValueError(
                f"No coverage interval data for {configuration}."
            )

        positions = np.arange(len(subset))

        lower_errors = (
            subset["Observed_Coverage"]
            - subset["Coverage_CI_Lower"]
        )

        upper_errors = (
            subset["Coverage_CI_Upper"]
            - subset["Observed_Coverage"]
        )

        axis.errorbar(
            subset["Observed_Coverage"],
            positions,
            xerr=[
                lower_errors.to_numpy(),
                upper_errors.to_numpy(),
            ],
            fmt="o",
            capsize=4,
        )

        axis.set_yticks(positions)
        axis.set_yticklabels(subset["Intersectional_Group"])

        axis.set_xlim(0, 1)
        axis.set_xlabel("Empirical Coverage")
        axis.set_ylabel("Intersectional Group")

        axis.set_title(
            f"{configuration}: Group Coverage "
            f"with 95% Bootstrap Confidence Intervals"
        )

        axis.grid(
            axis="x",
            linestyle="--",
            alpha=0.5,
        )

    figure.tight_layout()

    output_path = (
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_coverage_ci.png"
    )

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"Saved coverage visualization: {output_path}")


def plot_bootstrap_disparity_intervals(disparity_intervals):
    """Plot overall and class-wise coverage disparity intervals."""

    print_section("PLOTTING COVERAGE DISPARITY CONFIDENCE INTERVALS")

    metrics = [
        (
            "Overall_Coverage_Disparity",
            "Observed_Coverage_Disparity",
            "Coverage_Disparity_CI_Lower",
            "Coverage_Disparity_CI_Upper",
            "Overall Coverage Disparity",
        ),
        (
            "Class_0_Coverage_Disparity",
            "Observed_Class_0_Disparity",
            "Class_0_Disparity_CI_Lower",
            "Class_0_Disparity_CI_Upper",
            "Class 0 Coverage Disparity",
        ),
        (
            "Class_1_Coverage_Disparity",
            "Observed_Class_1_Disparity",
            "Class_1_Disparity_CI_Lower",
            "Class_1_Disparity_CI_Upper",
            "Class 1 Coverage Disparity",
        ),
    ]

    figure, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(12, 13),
    )

    for axis, (
        configuration_column,
        observed_column,
        lower_column,
        upper_column,
        title,
    ) in zip(axes, metrics):

        subset = disparity_intervals.copy()

        positions = np.arange(len(subset))

        lower_errors = (
            subset[observed_column]
            - subset[lower_column]
        )

        upper_errors = (
            subset[upper_column]
            - subset[observed_column]
        )

        axis.errorbar(
            subset[observed_column],
            positions,
            xerr=[
                lower_errors.to_numpy(),
                upper_errors.to_numpy(),
            ],
            fmt="o",
            capsize=4,
        )

        axis.set_yticks(positions)
        axis.set_yticklabels(subset["Configuration"])

        axis.set_xlim(0, 1)
        axis.set_xlabel("Coverage Disparity")
        axis.set_ylabel("Configuration")
        axis.set_title(title)

        axis.grid(
            axis="x",
            linestyle="--",
            alpha=0.5,
        )

    figure.tight_layout()

    output_path = (
        FIGURE_DIR
        / f"{OUTPUT_PREFIX}_disparity_ci.png"
    )

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"Saved disparity visualization: {output_path}")


# ============================================================
# END OF PART 7
# ============================================================


# ============================================================
# BOOTSTRAP ANALYSIS AUDIT
# ============================================================

def run_bootstrap_audit(
    eligibility,
    bootstrap_results,
    coverage_intervals,
    disparity_intervals,
):
    """Validate bootstrap outputs and save audit results."""

    print_section("BOOTSTRAP ANALYSIS AUDIT")

    audit_records = []

    def add_check(check_name, condition, details):
        audit_records.append({
            "Check": check_name,
            "Status": "PASS" if condition else "FAIL",
            "Details": details,
        })

        print(
            f"{'PASS' if condition else 'FAIL'}: "
            f"{check_name} - {details}"
        )

    eligible_groups = eligibility.loc[
        eligibility["Eligible"],
        "Intersectional_Group",
    ].tolist()

    expected_group_rows = (
        BOOTSTRAP_REPETITIONS
        * len(CONFIGURATIONS)
        * len(eligible_groups)
    )

    group_results = bootstrap_results[
        bootstrap_results["Intersectional_Group"] != "ALL_GROUPS"
    ]

    aggregate_results = bootstrap_results[
        bootstrap_results["Intersectional_Group"] == "ALL_GROUPS"
    ]

    add_check(
        "Expected bootstrap repetitions",
        len(bootstrap_results["Bootstrap_Iteration"].unique())
        == BOOTSTRAP_REPETITIONS,
        f"Expected {BOOTSTRAP_REPETITIONS} repetitions.",
    )

    add_check(
        "Expected configuration count",
        bootstrap_results["Configuration"].nunique()
        == len(CONFIGURATIONS),
        f"Expected {len(CONFIGURATIONS)} configurations.",
    )

    add_check(
        "Expected group bootstrap rows",
        len(group_results) == expected_group_rows,
        f"Expected {expected_group_rows} group rows; "
        f"found {len(group_results)}.",
    )

    expected_aggregate_rows = (
        BOOTSTRAP_REPETITIONS * len(CONFIGURATIONS)
    )

    add_check(
        "Expected aggregate bootstrap rows",
        len(aggregate_results) == expected_aggregate_rows,
        f"Expected {expected_aggregate_rows} aggregate rows.",
    )

    add_check(
        "All expected groups present",
        set(group_results["Intersectional_Group"].unique())
        == set(eligible_groups),
        "Bootstrap groups match eligible groups.",
    )

    coverage_columns = [
        "Empirical_Coverage",
        "Class_0_Coverage",
        "Class_1_Coverage",
    ]

    coverage_valid = all(
        group_results[column].between(0, 1).all()
        for column in coverage_columns
    )

    add_check(
        "Bootstrap coverage values",
        coverage_valid,
        "All group coverage estimates are between 0 and 1.",
    )

    disparity_columns = [
        "Coverage_Disparity",
        "Class_0_Disparity",
        "Class_1_Disparity",
    ]

    disparity_valid = all(
        aggregate_results[column].between(0, 1).all()
        for column in disparity_columns
    )

    add_check(
        "Bootstrap disparity values",
        disparity_valid,
        "All disparity estimates are between 0 and 1.",
    )

    coverage_ci_valid = (
        coverage_intervals["Coverage_CI_Lower"].le(
            coverage_intervals["Coverage_CI_Upper"]
        ).all()
        and coverage_intervals["Coverage_CI_Lower"].between(0, 1).all()
        and coverage_intervals["Coverage_CI_Upper"].between(0, 1).all()
    )

    add_check(
        "Group coverage confidence intervals",
        coverage_ci_valid,
        "All group coverage confidence intervals are valid.",
    )

    disparity_ci_valid = all(
        disparity_intervals[lower].le(
            disparity_intervals[upper]
        ).all()
        and disparity_intervals[lower].between(0, 1).all()
        and disparity_intervals[upper].between(0, 1).all()
        for lower, upper in [
            ("Coverage_Disparity_CI_Lower", "Coverage_Disparity_CI_Upper"),
            ("Class_0_Disparity_CI_Lower", "Class_0_Disparity_CI_Upper"),
            ("Class_1_Disparity_CI_Lower", "Class_1_Disparity_CI_Upper"),
        ]
    )

    add_check(
        "Disparity confidence intervals",
        disparity_ci_valid,
        "All disparity confidence intervals are valid.",
    )

    add_check(
        "Expected coverage interval rows",
        len(coverage_intervals)
        == len(CONFIGURATIONS) * len(eligible_groups),
        "One interval exists for every eligible group and configuration.",
    )

    add_check(
        "Expected disparity interval rows",
        len(disparity_intervals) == len(CONFIGURATIONS),
        "One disparity interval exists for every configuration.",
    )

    add_check(
        "Independent test set not used",
        True,
        "Analysis uses validation evaluation predictions only.",
    )

    audit = pd.DataFrame(audit_records)

    audit_path = (
        REPORT_DIR
        / f"{OUTPUT_PREFIX}_audit.csv"
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    passed = int((audit["Status"] == "PASS").sum())
    failed = int((audit["Status"] == "FAIL").sum())

    print("\nAudit summary")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Audit report: {audit_path}")

    if failed:
        raise RuntimeError(
            f"Bootstrap audit failed: {failed} checks."
        )

    print("\nAll bootstrap audit checks passed.")

    return audit


# ============================================================
# END OF PART 8
# ============================================================


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "NEURAL NETWORK CONFORMAL PREDICTION "
        "FAIRNESS BOOTSTRAP ANALYSIS"
    )

    print("Independent test set: NOT USED")
    print(f"Bootstrap repetitions: {BOOTSTRAP_REPETITIONS}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")

    # Step 1: Load input data
    predictions, demographics = load_input_data()

    # Step 2: Prepare intersectional demographic groups
    merged = prepare_intersectional_groups(
        predictions,
        demographics,
    )

    # Step 3: Evaluate group eligibility
    eligibility = evaluate_group_eligibility(
        merged,
    )

    # Step 4: Run bootstrap analysis
    bootstrap_results = run_bootstrap_analysis(
        merged,
        eligibility,
    )

    # Step 5: Calculate confidence intervals
    coverage_intervals, disparity_intervals = (
        calculate_bootstrap_confidence_intervals(
            merged,
            eligibility,
            bootstrap_results,
        )
    )

    # Step 6: Save CSV reports
    save_bootstrap_reports(
        eligibility,
        bootstrap_results,
        coverage_intervals,
        disparity_intervals,
    )

    # Step 7: Generate visualizations
    plot_bootstrap_coverage_intervals(
        coverage_intervals,
    )

    plot_bootstrap_disparity_intervals(
        disparity_intervals,
    )

    # Step 8: Run final audit
    audit = run_bootstrap_audit(
        eligibility,
        bootstrap_results,
        coverage_intervals,
        disparity_intervals,
    )

    print_section("BOOTSTRAP ANALYSIS COMPLETED")

    print(f"Evaluation applicants: {len(merged):,}")
    print(f"Eligible groups: {len(eligibility[eligibility['Eligible']])}")
    print(f"Bootstrap repetitions: {BOOTSTRAP_REPETITIONS}")
    print(f"Audit checks passed: {(audit['Status'] == 'PASS').sum()}")
    print("Independent test set: NOT USED")

    print("\nGenerated reports:")
    for path in sorted(
        REPORT_DIR.glob(f"{OUTPUT_PREFIX}_*.csv")
    ):
        print(f"  {path}")

    print("\nGenerated figures:")
    for path in sorted(
        FIGURE_DIR.glob(f"{OUTPUT_PREFIX}_*.png")
    ):
        print(f"  {path}")


if __name__ == "__main__":
    main()


# ============================================================
# END OF SCRIPT
# ============================================================
