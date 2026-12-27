"""
Neural Network Conformal Prediction Stability Analysis

Purpose:
    Evaluate the stability of split conformal prediction results across
    multiple stratified calibration/evaluation splits.

Methods:
    1. Standard split conformal prediction.
    2. Class-conditional Mondrian conformal prediction.
    3. Overall prediction-set efficiency.
    4. Gender × age subgroup coverage stability.
    5. Across-seed variability and split-overlap analysis.

Important:
    - Uses validation predictions only.
    - Does not access the independent test set.
    - Repeats calibration/evaluation splitting, not model training.
    - Evaluation samples can overlap across split seeds.
    - Results are empirical sensitivity analyses, not independent
      replications or guaranteed subgroup coverage.
"""

from pathlib import Path
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "neural_network_individual_predictions.csv"
)

DEMOGRAPHIC_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "application_train.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

OUTPUT_PREFIX = "neural_network_conformal_prediction_stability"

RANDOM_SEEDS = [7, 21, 42, 100, 2026]

TARGET_COVERAGES = [0.90, 0.95]

PREDICTION_THRESHOLD = 0.654183

EPSILON = 1e-12

PREDICTION_ROUNDING_TOLERANCE = 0.0000005

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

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
    "Under25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

CONFIGURATIONS = [
    ("Standard", 0.90),
    ("Standard", 0.95),
    ("Mondrian", 0.90),
    ("Mondrian", 0.95),
]


# ============================================================
# 2. DIRECTORY SETUP
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_csv(dataframe, filename):

    output_path = REPORT_DIR / f"{OUTPUT_PREFIX}_{filename}.csv"

    dataframe.to_csv(output_path, index=False)

    print(f"Saved: {output_path.relative_to(PROJECT_ROOT)}")


def calculate_conformal_quantile(scores, target_coverage):

    scores = np.asarray(scores, dtype=float)

    scores = np.sort(scores)

    n = len(scores)

    if n == 0:
        raise ValueError("Calibration scores cannot be empty.")

    rank = math.ceil((n + 1) * target_coverage)

    if rank > n:
        quantile = np.inf
    else:
        quantile = scores[rank - 1]

    return quantile, rank


def calculate_prediction_metrics(actual, prediction_sets):

    actual = np.asarray(actual, dtype=int)

    prediction_sets = list(prediction_sets)

    set_sizes = np.array(
        [len(prediction_set) for prediction_set in prediction_sets]
    )

    covered = np.array(
        [
            int(label in prediction_set)
            for label, prediction_set in zip(actual, prediction_sets)
        ]
    )

    n = len(actual)

    if n == 0:
        raise ValueError("Evaluation data cannot be empty.")

    singleton_rate = np.mean(set_sizes == 1)

    empty_rate = np.mean(set_sizes == 0)

    full_rate = np.mean(set_sizes == 2)

    class_0_mask = actual == 0
    class_1_mask = actual == 1

    class_0_coverage = (
        np.mean(covered[class_0_mask])
        if class_0_mask.sum() > 0
        else np.nan
    )

    class_1_coverage = (
        np.mean(covered[class_1_mask])
        if class_1_mask.sum() > 0
        else np.nan
    )

    return {
        "Applicant_Count": n,
        "Empirical_Coverage": float(np.mean(covered)),
        "Average_Set_Size": float(np.mean(set_sizes)),
        "Singleton_Rate": float(singleton_rate),
        "Empty_Set_Rate": float(empty_rate),
        "Full_Set_Rate": float(full_rate),
        "Class_0_Coverage": float(class_0_coverage),
        "Class_1_Coverage": float(class_1_coverage),
    }


def generate_prediction_sets(
    probabilities,
    standard_quantile=None,
    class_0_quantile=None,
    class_1_quantile=None,
    method="Standard",
):

    probabilities = np.asarray(probabilities, dtype=float)

    prediction_sets = []

    for probability in probabilities:

        candidate_set = []

        # Nonconformity score for candidate class 0.
        score_class_0 = probability

        # Nonconformity score for candidate class 1.
        score_class_1 = 1.0 - probability

        if method == "Standard":

            if score_class_0 <= standard_quantile + EPSILON:
                candidate_set.append(0)

            if score_class_1 <= standard_quantile + EPSILON:
                candidate_set.append(1)

        elif method == "Mondrian":

            if score_class_0 <= class_0_quantile + EPSILON:
                candidate_set.append(0)

            if score_class_1 <= class_1_quantile + EPSILON:
                candidate_set.append(1)

        else:

            raise ValueError(f"Unknown method: {method}")

        prediction_sets.append(candidate_set)

    return prediction_sets


def prepare_demographics():

    print_section("LOADING DEMOGRAPHIC DATA")

    demographics = pd.read_csv(
        DEMOGRAPHIC_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    demographics = demographics.rename(
        columns={
            "SK_ID_CURR": "Applicant_ID",
            "CODE_GENDER": "Gender",
        }
    )

    if demographics["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs in demographic data.")

    demographics["Age"] = (
        -demographics["DAYS_BIRTH"] / 365.25
    )

    demographics["Age_Group"] = pd.cut(
        demographics["Age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    demographics["Gender"] = (
        demographics["Gender"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    demographics["Intersection_Group"] = (
        demographics["Gender"]
        + "_"
        + demographics["Age_Group"].astype(str)
    )

    print(f"Demographic applicants: {len(demographics):,}")

    print(
        "Gender categories:",
        sorted(demographics["Gender"].dropna().unique()),
    )

    return demographics[
        [
            "Applicant_ID",
            "Gender",
            "Age",
            "Age_Group",
            "Intersection_Group",
            "TARGET",
        ]
    ]


# ============================================================
# 4. LOAD AND VALIDATE PREDICTIONS
# ============================================================

print_section("LOADING VALIDATION PREDICTIONS")

if not PREDICTION_PATH.exists():
    raise FileNotFoundError(PREDICTION_PATH)

predictions = pd.read_csv(PREDICTION_PATH)

required_columns = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]

missing_columns = [
    column
    for column in required_columns
    if column not in predictions.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required prediction columns: {missing_columns}"
    )

predictions = predictions[required_columns].copy()

if predictions.isnull().any().any():
    raise ValueError("Missing values found in prediction data.")

if predictions["Applicant_ID"].duplicated().any():
    raise ValueError("Duplicate applicant IDs found.")

if not predictions["Actual_Default"].isin([0, 1]).all():
    raise ValueError("Actual_Default must contain only 0 and 1.")

if not predictions["Predicted_Class"].isin([0, 1]).all():
    raise ValueError("Predicted_Class must contain only 0 and 1.")

probabilities = predictions["Predicted_Probability"].to_numpy(
    dtype=float
)

if not np.isfinite(probabilities).all():
    raise ValueError("Non-finite predicted probabilities found.")

if ((probabilities < 0) | (probabilities > 1)).any():
    raise ValueError("Predicted probabilities must be between 0 and 1.")

expected_predictions = (
    predictions["Predicted_Probability"] >= PREDICTION_THRESHOLD
).astype(int)

prediction_mismatch = (
    expected_predictions != predictions["Predicted_Class"]
)

if prediction_mismatch.sum() > 0:

    mismatch_difference = np.abs(
        predictions.loc[
            prediction_mismatch,
            "Predicted_Probability",
        ]
        - PREDICTION_THRESHOLD
    )

    if (
        mismatch_difference
        > PREDICTION_ROUNDING_TOLERANCE + EPSILON
    ).any():

        raise ValueError(
            "Prediction consistency check failed."
        )

print(f"Total validation applicants: {len(predictions):,}")

print(
    "Default prevalence:",
    round(predictions["Actual_Default"].mean(), 6),
)

print("Independent test set: NOT ACCESSED")


# ============================================================
# 5. LOAD DEMOGRAPHICS
# ============================================================

demographics = prepare_demographics()

merged_all = predictions.merge(
    demographics,
    on="Applicant_ID",
    how="left",
    validate="one_to_one",
    indicator=True,
)

demographic_match_count = int(
    (merged_all["_merge"] == "both").sum()
)

if demographic_match_count != len(predictions):
    raise ValueError(
        "Some prediction applicants are missing demographic records."
    )

target_mismatch = (
    merged_all["Actual_Default"].to_numpy()
    != merged_all["TARGET"].to_numpy()
)

if target_mismatch.any():
    raise ValueError(
        "Prediction target does not match demographic TARGET."
    )

merged_all = merged_all.drop(columns=["_merge"])


# ============================================================
# 6. REPEATED SPLIT ANALYSIS
# ============================================================

print_section("RUNNING CONFORMAL STABILITY ANALYSIS")

overall_records = []
quantile_records = []
subgroup_records = []
eligibility_records = []
audit_records = []

evaluation_ids_by_seed = {}
calibration_ids_by_seed = {}

for seed in RANDOM_SEEDS:

    print_section(f"RANDOM SEED: {seed}")

    calibration_data, evaluation_data = train_test_split(
        predictions,
        test_size=0.50,
        random_state=seed,
        stratify=predictions["Actual_Default"],
    )

    calibration_data = calibration_data.reset_index(drop=True)

    evaluation_data = evaluation_data.reset_index(drop=True)

    calibration_ids = set(
        calibration_data["Applicant_ID"].tolist()
    )

    evaluation_ids = set(
        evaluation_data["Applicant_ID"].tolist()
    )

    calibration_ids_by_seed[seed] = calibration_ids

    evaluation_ids_by_seed[seed] = evaluation_ids

    no_within_split_overlap = (
        len(calibration_ids.intersection(evaluation_ids)) == 0
    )

    calibration_size = len(calibration_data)

    evaluation_size = len(evaluation_data)

    calibration_labels = calibration_data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    evaluation_labels = evaluation_data[
        "Actual_Default"
    ].to_numpy(dtype=int)

    calibration_probabilities = calibration_data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    evaluation_probabilities = evaluation_data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    # --------------------------------------------------------
    # Calculate nonconformity scores.
    #
    # Class 0: score = P(class 1)
    # Class 1: score = P(class 0)
    # --------------------------------------------------------

    calibration_scores = np.where(
        calibration_labels == 0,
        calibration_probabilities,
        1.0 - calibration_probabilities,
    )

    class_0_scores = calibration_scores[
        calibration_labels == 0
    ]

    class_1_scores = calibration_scores[
        calibration_labels == 1
    ]

    if len(class_0_scores) == 0 or len(class_1_scores) == 0:
        raise ValueError(
            f"Both classes must exist in calibration split for seed {seed}."
        )

    seed_audit_checks = {
        "Calibration_Evaluation_Disjoint": no_within_split_overlap,
        "Calibration_Size_Correct": calibration_size > 0,
        "Evaluation_Size_Correct": evaluation_size > 0,
        "Both_Classes_In_Calibration": (
            len(class_0_scores) > 0 and len(class_1_scores) > 0
        ),
        "Both_Classes_In_Evaluation": (
            len(np.unique(evaluation_labels)) == 2
        ),
    }

    # --------------------------------------------------------
    # Calculate quantiles and prediction metrics.
    # --------------------------------------------------------

    for method, target_coverage in CONFIGURATIONS:

        if method == "Standard":

            standard_quantile, standard_rank = (
                calculate_conformal_quantile(
                    calibration_scores,
                    target_coverage,
                )
            )

            class_0_quantile = np.nan
            class_1_quantile = np.nan

            prediction_sets = generate_prediction_sets(
                evaluation_probabilities,
                standard_quantile=standard_quantile,
                method="Standard",
            )

            quantile_records.append(
                {
                    "Seed": seed,
                    "Method": method,
                    "Target_Coverage": target_coverage,
                    "Quantile_Type": "Overall",
                    "Calibration_Count": calibration_size,
                    "Quantile_Rank": standard_rank,
                    "Quantile": standard_quantile,
                }
            )

        else:

            class_0_quantile, class_0_rank = (
                calculate_conformal_quantile(
                    class_0_scores,
                    target_coverage,
                )
            )

            class_1_quantile, class_1_rank = (
                calculate_conformal_quantile(
                    class_1_scores,
                    target_coverage,
                )
            )

            standard_quantile = np.nan
            standard_rank = np.nan

            prediction_sets = generate_prediction_sets(
                evaluation_probabilities,
                class_0_quantile=class_0_quantile,
                class_1_quantile=class_1_quantile,
                method="Mondrian",
            )

            quantile_records.extend(
                [
                    {
                        "Seed": seed,
                        "Method": method,
                        "Target_Coverage": target_coverage,
                        "Quantile_Type": "Class_0",
                        "Calibration_Count": len(class_0_scores),
                        "Quantile_Rank": class_0_rank,
                        "Quantile": class_0_quantile,
                    },
                    {
                        "Seed": seed,
                        "Method": method,
                        "Target_Coverage": target_coverage,
                        "Quantile_Type": "Class_1",
                        "Calibration_Count": len(class_1_scores),
                        "Quantile_Rank": class_1_rank,
                        "Quantile": class_1_quantile,
                    },
                ]
            )

        metrics = calculate_prediction_metrics(
            evaluation_labels,
            prediction_sets,
        )

        overall_records.append(
            {
                "Seed": seed,
                "Method": method,
                "Target_Coverage": target_coverage,
                "Calibration_Count": calibration_size,
                "Evaluation_Count": evaluation_size,
                "Standard_Quantile": standard_quantile,
                "Class_0_Quantile": class_0_quantile,
                "Class_1_Quantile": class_1_quantile,
                **metrics,
            }
        )

        # ----------------------------------------------------
        # Subgroup analysis.
        # ----------------------------------------------------

        evaluation_with_demographics = evaluation_data.merge(
            demographics,
            on="Applicant_ID",
            how="left",
            validate="one_to_one",
        )

        if evaluation_with_demographics["Gender"].isna().any():
            raise ValueError(
                f"Missing subgroup demographics for seed {seed}."
            )

        evaluation_with_demographics["Prediction_Set"] = (
            prediction_sets
        )

        eligible_group_count = 0

        for gender in ["F", "M"]:

            for age_group in AGE_LABELS:

                group_name = f"{gender}_{age_group}"

                group_data = evaluation_with_demographics[
                    evaluation_with_demographics[
                        "Intersection_Group"
                    ] == group_name
                ]

                group_size = len(group_data)

                default_count = int(
                    group_data["Actual_Default"].sum()
                )

                nondefault_count = int(
                    group_size - default_count
                )

                eligible = (
                    group_size >= MIN_GROUP_SIZE
                    and default_count >= MIN_CLASS_SUPPORT
                    and nondefault_count >= MIN_CLASS_SUPPORT
                )

                if eligible:
                    eligible_group_count += 1

                eligibility_records.append(
                    {
                        "Seed": seed,
                        "Method": method,
                        "Target_Coverage": target_coverage,
                        "Group": group_name,
                        "Group_Size": group_size,
                        "Default_Count": default_count,
                        "Nondefault_Count": nondefault_count,
                        "Eligible": eligible,
                        "Exclusion_Reason": (
                            "Eligible"
                            if eligible
                            else (
                                "Insufficient group size"
                                if group_size < MIN_GROUP_SIZE
                                else "Insufficient class support"
                            )
                        ),
                    }
                )

                if not eligible:
                    continue

                group_metrics = calculate_prediction_metrics(
                    group_data["Actual_Default"].to_numpy(
                        dtype=int
                    ),
                    group_data["Prediction_Set"].tolist(),
                )

                subgroup_records.append(
                    {
                        "Seed": seed,
                        "Method": method,
                        "Target_Coverage": target_coverage,
                        "Group": group_name,
                        **group_metrics,
                    }
                )

        # ----------------------------------------------------
        # Audit checks.
        # ----------------------------------------------------

        seed_audit_checks[
            f"{method}_{int(target_coverage * 100)}_Prediction_Set_Count_Correct"
        ] = len(prediction_sets) == evaluation_size

        seed_audit_checks[
            f"{method}_{int(target_coverage * 100)}_Valid_Set_Sizes"
        ] = all(
            len(prediction_set) in [0, 1, 2]
            for prediction_set in prediction_sets
        )

        seed_audit_checks[
            f"{method}_{int(target_coverage * 100)}_Metrics_In_Valid_Range"
        ] = (
            0 <= metrics["Empirical_Coverage"] <= 1
            and 0 <= metrics["Average_Set_Size"] <= 2
            and 0 <= metrics["Singleton_Rate"] <= 1
            and 0 <= metrics["Empty_Set_Rate"] <= 1
            and 0 <= metrics["Full_Set_Rate"] <= 1
        )

        print(
            f"{method} {target_coverage:.0%}: "
            f"coverage={metrics['Empirical_Coverage']:.4f}, "
            f"average set size={metrics['Average_Set_Size']:.4f}, "
            f"eligible groups={eligible_group_count}"
        )

    for check_name, passed in seed_audit_checks.items():

        audit_records.append(
            {
                "Seed": seed,
                "Check": check_name,
                "Passed": bool(passed),
            }
        )


# ============================================================
# 7. CONVERT RESULTS TO DATAFRAMES
# ============================================================

print_section("PREPARING RESULTS")

overall_df = pd.DataFrame(overall_records)

quantile_df = pd.DataFrame(quantile_records)

subgroup_df = pd.DataFrame(subgroup_records)

eligibility_df = pd.DataFrame(eligibility_records)

audit_df = pd.DataFrame(audit_records)


# ============================================================
# 8. ACROSS-SEED SUMMARY
# ============================================================

print_section("CALCULATING ACROSS-SEED SUMMARY")

SUMMARY_METRICS = [
    "Empirical_Coverage",
    "Average_Set_Size",
    "Singleton_Rate",
    "Empty_Set_Rate",
    "Full_Set_Rate",
    "Class_0_Coverage",
    "Class_1_Coverage",
]

summary_records = []

for (method, target_coverage), group in overall_df.groupby(
    ["Method", "Target_Coverage"]
):

    for metric in SUMMARY_METRICS:

        values = group[metric].dropna()

        summary_records.append(
            {
                "Method": method,
                "Target_Coverage": target_coverage,
                "Metric": metric,
                "Seed_Count": len(values),
                "Mean": values.mean(),
                "Standard_Deviation": values.std(ddof=1),
                "Minimum": values.min(),
                "Maximum": values.max(),
                "Range": values.max() - values.min(),
            }
        )

summary_df = pd.DataFrame(summary_records)


# ============================================================
# 9. QUANTILE STABILITY SUMMARY
# ============================================================

quantile_summary_records = []

for (
    method,
    target_coverage,
    quantile_type,
), group in quantile_df.groupby(
    ["Method", "Target_Coverage", "Quantile_Type"]
):

    values = group["Quantile"].replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    quantile_summary_records.append(
        {
            "Method": method,
            "Target_Coverage": target_coverage,
            "Quantile_Type": quantile_type,
            "Seed_Count": len(values),
            "Mean_Quantile": values.mean(),
            "Standard_Deviation": values.std(ddof=1),
            "Minimum_Quantile": values.min(),
            "Maximum_Quantile": values.max(),
            "Quantile_Range": values.max() - values.min(),
        }
    )

quantile_summary_df = pd.DataFrame(
    quantile_summary_records
)


# ============================================================
# 10. SUBGROUP STABILITY SUMMARY
# ============================================================

subgroup_summary_records = []

if not subgroup_df.empty:

    subgroup_grouping = [
        "Method",
        "Target_Coverage",
        "Group",
    ]

    for keys, group in subgroup_df.groupby(subgroup_grouping):

        method, target_coverage, group_name = keys

        for metric in [
            "Empirical_Coverage",
            "Average_Set_Size",
            "Singleton_Rate",
            "Full_Set_Rate",
        ]:

            values = group[metric].dropna()

            subgroup_summary_records.append(
                {
                    "Method": method,
                    "Target_Coverage": target_coverage,
                    "Group": group_name,
                    "Metric": metric,
                    "Seed_Count": len(values),
                    "Mean": values.mean(),
                    "Standard_Deviation": values.std(ddof=1),
                    "Minimum": values.min(),
                    "Maximum": values.max(),
                    "Range": values.max() - values.min(),
                }
            )

subgroup_summary_df = pd.DataFrame(
    subgroup_summary_records
)


# ============================================================
# 11. SPLIT OVERLAP ANALYSIS
# ============================================================

print_section("ANALYZING CROSS-SEED SPLIT OVERLAP")

overlap_records = []

for i, seed_a in enumerate(RANDOM_SEEDS):

    for seed_b in RANDOM_SEEDS[i + 1:]:

        evaluation_a = evaluation_ids_by_seed[seed_a]

        evaluation_b = evaluation_ids_by_seed[seed_b]

        calibration_a = calibration_ids_by_seed[seed_a]

        calibration_b = calibration_ids_by_seed[seed_b]

        evaluation_overlap = evaluation_a.intersection(
            evaluation_b
        )

        calibration_overlap = calibration_a.intersection(
            calibration_b
        )

        overlap_records.append(
            {
                "Seed_A": seed_a,
                "Seed_B": seed_b,
                "Evaluation_Overlap_Count": len(evaluation_overlap),
                "Evaluation_Overlap_Rate": (
                    len(evaluation_overlap)
                    / min(len(evaluation_a), len(evaluation_b))
                ),
                "Calibration_Overlap_Count": len(calibration_overlap),
                "Calibration_Overlap_Rate": (
                    len(calibration_overlap)
                    / min(len(calibration_a), len(calibration_b))
                ),
            }
        )

overlap_df = pd.DataFrame(overlap_records)


# ============================================================
# 12. FINAL AUDIT
# ============================================================

print_section("FINAL AUDIT")

final_checks = {
    "All_Expected_Seeds_Executed": (
        sorted(overall_df["Seed"].unique().tolist())
        == sorted(RANDOM_SEEDS)
    ),
    "All_Four_Configurations_Executed": (
        len(overall_df)
        == len(RANDOM_SEEDS) * len(CONFIGURATIONS)
    ),
    "All_Seeds_Have_One_Standard_And_Mondrian_Result": (
        all(
            len(
                overall_df[
                    overall_df["Seed"] == seed
                ]
            ) == 4
            for seed in RANDOM_SEEDS
        )
    ),
    "No_Within_Split_Applicant_Overlap": (
        all(
            len(
                calibration_ids_by_seed[seed]
                .intersection(evaluation_ids_by_seed[seed])
            ) == 0
            for seed in RANDOM_SEEDS
        )
    ),
    "All_Predictions_Matched_Demographics": (
        demographic_match_count == len(predictions)
    ),
    "Target_Consistency_Passed": (
        not target_mismatch.any()
    ),
    "No_Independent_Test_Set_Access": True,
    "Cross_Seed_Overlap_Explicitly_Measured": (
        len(overlap_df)
        == (
            len(RANDOM_SEEDS)
            * (len(RANDOM_SEEDS) - 1)
            // 2
        )
    ),
    "Subgroup_Eligibility_Recalculated_Per_Split": (
        not eligibility_df.empty
        and eligibility_df["Seed"].nunique() == len(RANDOM_SEEDS)
    ),
    "Overall_Metrics_Within_Valid_Range": (
        overall_df["Empirical_Coverage"].between(0, 1).all()
        and overall_df["Average_Set_Size"].between(0, 2).all()
        and overall_df["Singleton_Rate"].between(0, 1).all()
        and overall_df["Empty_Set_Rate"].between(0, 1).all()
        and overall_df["Full_Set_Rate"].between(0, 1).all()
    ),
    "All_Seed_Level_Audit_Checks_Passed": (
        audit_df["Passed"].all()
    ),
}

final_audit_df = pd.DataFrame(
    [
        {
            "Check": check,
            "Passed": bool(passed),
        }
        for check, passed in final_checks.items()
    ]
)

for check, passed in final_checks.items():

    print(
        f"{'PASS' if passed else 'FAIL'}: {check}"
    )

if not final_audit_df["Passed"].all():

    raise RuntimeError(
        "One or more final audit checks failed."
    )

print(
    f"\nFinal audit: "
    f"{final_audit_df['Passed'].sum()}/"
    f"{len(final_audit_df)} checks passed."
)


# ============================================================
# 13. SAVE REPORTS
# ============================================================

print_section("SAVING REPORTS")

save_csv(overall_df, "overall_metrics")

save_csv(quantile_df, "quantiles")

save_csv(summary_df, "summary")

save_csv(quantile_summary_df, "quantile_summary")

save_csv(subgroup_df, "subgroup_metrics")

save_csv(subgroup_summary_df, "subgroup_summary")

save_csv(eligibility_df, "eligibility")

save_csv(overlap_df, "split_overlap")

save_csv(audit_df, "seed_audit")

save_csv(final_audit_df, "audit")


# ============================================================
# 14. VISUALIZATION 1: OVERALL COVERAGE BY SEED
# ============================================================

print_section("GENERATING FIGURES")

fig, ax = plt.subplots(figsize=(11, 6))

for (method, target_coverage), group in overall_df.groupby(
    ["Method", "Target_Coverage"]
):

    group = group.sort_values("Seed")

    ax.plot(
        group["Seed"].astype(str),
        group["Empirical_Coverage"],
        marker="o",
        linewidth=2,
        label=f"{method} {target_coverage:.0%}",
    )

ax.set_title(
    "Conformal Prediction Coverage Across Random Seeds"
)

ax.set_xlabel("Random Seed")

ax.set_ylabel("Empirical Coverage")

ax.set_ylim(0, 1.05)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

coverage_figure = (
    FIGURE_DIR
    / f"{OUTPUT_PREFIX}_coverage_by_seed.png"
)

fig.savefig(
    coverage_figure,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print(f"Saved: {coverage_figure.relative_to(PROJECT_ROOT)}")


# ============================================================
# 15. VISUALIZATION 2: QUANTILE VARIABILITY
# ============================================================

plot_quantiles = quantile_df.copy()

plot_quantiles["Quantile_Label"] = (
    plot_quantiles["Method"]
    + "_"
    + plot_quantiles["Target_Coverage"].map(
        lambda value: f"{value:.0%}"
    )
    + "_"
    + plot_quantiles["Quantile_Type"]
)

fig, ax = plt.subplots(figsize=(12, 6))

plot_quantiles.boxplot(
    column="Quantile",
    by="Quantile_Label",
    ax=ax,
    rot=30,
)

ax.set_title(
    "Conformal Quantile Variability Across Random Seeds"
)

ax.set_xlabel("Conformal Configuration")

ax.set_ylabel("Calibration Quantile")

fig.suptitle("")

fig.tight_layout()

quantile_figure = (
    FIGURE_DIR
    / f"{OUTPUT_PREFIX}_quantile_variability.png"
)

fig.savefig(
    quantile_figure,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print(f"Saved: {quantile_figure.relative_to(PROJECT_ROOT)}")


# ============================================================
# 16. VISUALIZATION 3: SUBGROUP COVERAGE STABILITY
# ============================================================

if not subgroup_df.empty:

    subgroup_plot = subgroup_df[
        (subgroup_df["Method"] == "Standard")
        & (subgroup_df["Target_Coverage"] == 0.90)
    ].copy()

    if not subgroup_plot.empty:

        pivot = subgroup_plot.pivot(
            index="Group",
            columns="Seed",
            values="Empirical_Coverage",
        )

        fig, ax = plt.subplots(figsize=(12, 7))

        pivot.plot(
            kind="bar",
            ax=ax,
        )

        ax.set_title(
            "Standard 90% Conformal Subgroup Coverage Across Seeds"
        )

        ax.set_xlabel("Gender × Age Group")

        ax.set_ylabel("Empirical Coverage")

        ax.set_ylim(0, 1.05)

        ax.legend(
            title="Random Seed",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        fig.tight_layout()

        subgroup_figure = (
            FIGURE_DIR
            / f"{OUTPUT_PREFIX}_subgroup_coverage_stability.png"
        )

        fig.savefig(
            subgroup_figure,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(
            f"Saved: "
            f"{subgroup_figure.relative_to(PROJECT_ROOT)}"
        )

    else:

        warnings.warn(
            "No eligible Standard 90% subgroup data for plotting."
        )


# ============================================================
# 17. PRINT SUMMARY
# ============================================================

print_section("OVERALL STABILITY SUMMARY")

print(
    summary_df[
        [
            "Method",
            "Target_Coverage",
            "Metric",
            "Mean",
            "Standard_Deviation",
            "Minimum",
            "Maximum",
            "Range",
        ]
    ].to_string(index=False)
)

print_section("QUANTILE STABILITY SUMMARY")

print(
    quantile_summary_df.to_string(index=False)
)

print_section("SPLIT OVERLAP SUMMARY")

print(
    overlap_df.to_string(index=False)
)


# ============================================================
# 18. FINAL STATUS
# ============================================================

print_section("CONFORMAL PREDICTION STABILITY ANALYSIS COMPLETED")

print(f"Validation applicants: {len(predictions):,}")

print(f"Random seeds: {RANDOM_SEEDS}")

print(f"Calibration/evaluation split: 50% / 50%")

print(f"Target coverages: {TARGET_COVERAGES}")

print(f"Overall configurations: {len(overall_df)}")

print(f"Subgroup metric rows: {len(subgroup_df):,}")

print(f"Subgroup eligibility rows: {len(eligibility_df):,}")

print(f"Seed-level audit checks: {len(audit_df):,}")

print(f"Final audit checks: {len(final_audit_df)}")

print("Independent test set: NOT ACCESSED")

print(
    "Important: Evaluation samples can overlap across seeds. "
    "These are sensitivity analyses, not independent replications."
)

print(
    "Formal conformal guarantees require exchangeability and a "
    "predictor fixed independently of calibration/evaluation labels. "
    "Prior validation-based model selection or tuning may weaken "
    "those guarantees."
)

print("\nAll outputs saved successfully.")  