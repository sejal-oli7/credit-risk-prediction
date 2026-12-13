
"""Evaluate bootstrap stability of intersectional calibration subgroup rankings.

Validation predictions only.
The independent test set is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

RAW_DATA_PATH = Path(
    "data/raw/application_train.csv"
)

BASELINE_CALIBRATION_PATH = Path(
    "reports/neural_network_intersectional_calibration.csv"
)

BASELINE_RANKING_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking.csv"
)

BOOTSTRAP_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_stability.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_stability_summary.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_stability_audit.csv"
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20

NUMBER_OF_BINS = 10
BOOTSTRAP_REPETITIONS = 500
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

EXPECTED_ELIGIBLE_GROUPS = 11

GENDER_ORDER = ["F", "M"]

AGE_GROUP_ORDER = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

METRICS = {
    "Brier_Score": "Brier_Rank",
    "Expected_Calibration_Error": "ECE_Rank",
    "Maximum_Calibration_Error": "MCE_Rank",
    "Absolute_Calibration_Gap": "Calibration_Gap_Rank",
}

RANK_COLUMNS = list(METRICS.values())


# ---------------------------------------------------------------------
# VALIDATION DATA
# ---------------------------------------------------------------------

def load_validation_data():
    """Load saved validation predictions and matching demographics."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(RAW_DATA_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    if predictions.empty:
        raise ValueError("Validation predictions are empty.")

    if predictions["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs.")

    predictions["Actual_Default"] = pd.to_numeric(
        predictions["Actual_Default"],
        errors="raise",
    )

    predictions["Predicted_Probability"] = pd.to_numeric(
        predictions["Predicted_Probability"],
        errors="raise",
    )

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Actual_Default must contain only 0 and 1.")

    probabilities = predictions["Predicted_Probability"]

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities.")

    if not probabilities.between(0, 1).all():
        raise ValueError("Prediction probabilities must be in [0, 1].")

    demographics = pd.read_csv(
        RAW_DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
        ],
    )

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError("Duplicate demographic applicant IDs.")

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (results["_merge"] == "both").all():
        raise ValueError(
            "Some validation applicants have no matching demographics."
        )

    results.drop(
        columns=["SK_ID_CURR", "_merge"],
        inplace=True,
    )

    if len(results) != len(predictions):
        raise ValueError(
            "Applicant count changed after demographic merging."
        )

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if (
        results["Age_Years"].isna().any()
        or (results["Age_Years"] <= 0).any()
    ):
        raise ValueError("Invalid age values detected.")

    age_bins = [
        0,
        25,
        35,
        45,
        55,
        65,
        np.inf,
    ]

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=age_bins,
        labels=AGE_GROUP_ORDER,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError("Some applicants could not be assigned age groups.")

    results["CODE_GENDER"] = (
        results["CODE_GENDER"].astype(str)
    )

    results["Intersectional_Group"] = (
        results["CODE_GENDER"]
        + "_"
        + results["Age_Group"].astype(str).str.replace(
            " ",
            "",
            regex=False,
        )
    )

    return results


# ---------------------------------------------------------------------
# ELIGIBILITY
# ---------------------------------------------------------------------

def create_eligible_groups(results):
    """Apply existing intersectional subgroup eligibility criteria."""

    eligible_groups = []
    audit_rows = []

    for gender in GENDER_ORDER:

        for age_group in AGE_GROUP_ORDER:

            group_name = (
                f"{gender}_"
                + age_group.replace(" ", "")
            )

            group = results[
                (results["CODE_GENDER"] == gender)
                & (results["Age_Group"] == age_group)
            ].copy()

            applicant_count = len(group)

            default_support = int(
                group["Actual_Default"].sum()
            )

            non_default_support = (
                applicant_count - default_support
            )

            eligible = (
                applicant_count >= MIN_GROUP_SIZE
                and default_support >= MIN_CLASS_SUPPORT
                and non_default_support >= MIN_CLASS_SUPPORT
            )

            if applicant_count < MIN_GROUP_SIZE:
                reason = "Below minimum group size"
            elif default_support < MIN_CLASS_SUPPORT:
                reason = "Insufficient default support"
            elif non_default_support < MIN_CLASS_SUPPORT:
                reason = "Insufficient non-default support"
            else:
                reason = "Eligible"

            audit_rows.append(
                {
                    "Intersectional_Group": group_name,
                    "Applicant_Count": applicant_count,
                    "Actual_Default_Support": default_support,
                    "Actual_Non_Default_Support": non_default_support,
                    "Eligible_For_Bootstrap": eligible,
                    "Exclusion_Reason": reason,
                }
            )

            if eligible:
                eligible_groups.append(
                    (group_name, group)
                )

    if len(eligible_groups) != EXPECTED_ELIGIBLE_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_ELIGIBLE_GROUPS} eligible groups, "
            f"found {len(eligible_groups)}."
        )

    return eligible_groups, audit_rows


# ---------------------------------------------------------------------
# CALIBRATION METRICS
# ---------------------------------------------------------------------

def calculate_calibration_metrics(actual, probability):
    """Calculate the four original calibration ranking metrics."""

    actual = np.asarray(actual, dtype=int)

    probability = np.asarray(
        probability,
        dtype=float,
    )

    if len(actual) == 0:
        raise ValueError("Cannot calculate metrics on empty samples.")

    if len(actual) != len(probability):
        raise ValueError("Actual and probability lengths differ.")

    if not np.isfinite(probability).all():
        raise ValueError("Non-finite probabilities in bootstrap sample.")

    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Invalid actual labels.")

    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Probabilities outside [0, 1].")

    brier_score = float(
        brier_score_loss(actual, probability)
    )

    mean_probability = float(
        np.mean(probability)
    )

    observed_rate = float(
        np.mean(actual)
    )

    calibration_gap = float(
        mean_probability - observed_rate
    )

    absolute_calibration_gap = abs(
        calibration_gap
    )

    bin_edges = np.linspace(
        0,
        1,
        NUMBER_OF_BINS + 1,
    )

    bin_indices = np.digitize(
        probability,
        bin_edges[1:-1],
        right=False,
    )

    absolute_bin_errors = []
    bin_weights = []

    for bin_index in range(NUMBER_OF_BINS):

        mask = bin_indices == bin_index

        if not mask.any():
            continue

        bin_gap = (
            float(np.mean(probability[mask]))
            - float(np.mean(actual[mask]))
        )

        absolute_bin_errors.append(
            abs(bin_gap)
        )

        bin_weights.append(
            float(np.sum(mask) / len(actual))
        )

    if not absolute_bin_errors:
        raise ValueError("No non-empty calibration bins.")

    ece = float(
        np.sum(
            np.asarray(bin_weights)
            * np.asarray(absolute_bin_errors)
        )
    )

    mce = float(
        np.max(absolute_bin_errors)
    )

    return {
        "Brier_Score": brier_score,
        "Expected_Calibration_Error": ece,
        "Maximum_Calibration_Error": mce,
        "Absolute_Calibration_Gap": absolute_calibration_gap,
    }


# ---------------------------------------------------------------------
# BASELINE VALIDATION
# ---------------------------------------------------------------------

def load_and_validate_baseline(eligible_groups):
    """Verify existing reports against current eligibility."""

    for path in [
        BASELINE_CALIBRATION_PATH,
        BASELINE_RANKING_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    baseline = pd.read_csv(
        BASELINE_CALIBRATION_PATH
    )

    ranking = pd.read_csv(
        BASELINE_RANKING_PATH
    )

    eligible_names = {
        name
        for name, _ in eligible_groups
    }

    baseline_names = set(
        baseline.loc[
            baseline["Intersectional_Group"] != "Overall",
            "Intersectional_Group",
        ]
    )

    ranking_names = set(
        ranking["Intersectional_Group"]
    )

    if eligible_names != baseline_names:
        raise ValueError(
            "Current eligible groups do not match baseline calibration."
        )

    if eligible_names != ranking_names:
        raise ValueError(
            "Current eligible groups do not match baseline ranking."
        )

    if len(eligible_names) != EXPECTED_ELIGIBLE_GROUPS:
        raise ValueError("Unexpected number of eligible subgroups.")

    for metric in METRICS:

        if metric not in baseline.columns:
            raise ValueError(
                f"Missing baseline metric: {metric}"
            )

        values = pd.to_numeric(
            baseline.loc[
                baseline["Intersectional_Group"] != "Overall",
                metric,
            ],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid baseline metric values: {metric}"
            )

    return baseline, ranking


# ---------------------------------------------------------------------
# BOOTSTRAP RANKING
# ---------------------------------------------------------------------

def calculate_ranks(metric_records):
    """Rank all subgroups together for one bootstrap repetition."""

    frame = pd.DataFrame(metric_records)

    for metric, rank_column in METRICS.items():

        frame[rank_column] = frame[metric].rank(
            method="average",
            ascending=True,
        )

    frame["Mean_Rank"] = frame[
        RANK_COLUMNS
    ].mean(axis=1)

    frame["Composite_Rank"] = frame[
        "Mean_Rank"
    ].rank(
        method="average",
        ascending=True,
    )

    frame["Best_Metric_Count"] = (
        frame[RANK_COLUMNS] == 1
    ).sum(axis=1)

    frame["Worst_Metric_Count"] = (
        frame[RANK_COLUMNS] == EXPECTED_ELIGIBLE_GROUPS
    ).sum(axis=1)

    return frame


def run_bootstrap(eligible_groups):
    """Bootstrap applicants within each subgroup and rank all groups."""

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    records = []

    print("\nStarting bootstrap ranking stability analysis...")
    print(f"Eligible subgroups: {len(eligible_groups)}")
    print(f"Bootstrap repetitions: {BOOTSTRAP_REPETITIONS}")
    print(f"Calibration bins: {NUMBER_OF_BINS}")
    print(f"Random seed: {RANDOM_STATE}")

    for repetition in range(
        1,
        BOOTSTRAP_REPETITIONS + 1,
    ):

        metric_records = []

        for group_name, group in eligible_groups:

            actual = group[
                "Actual_Default"
            ].to_numpy(dtype=int)

            probability = group[
                "Predicted_Probability"
            ].to_numpy(dtype=float)

            applicant_count = len(group)

            sampled_indices = rng.integers(
                low=0,
                high=applicant_count,
                size=applicant_count,
            )

            sampled_actual = actual[
                sampled_indices
            ]

            sampled_probability = probability[
                sampled_indices
            ]

            metrics = calculate_calibration_metrics(
                sampled_actual,
                sampled_probability,
            )

            metric_records.append(
                {
                    "Intersectional_Group": group_name,
                    "Applicant_Count": applicant_count,
                    **metrics,
                }
            )

        ranked = calculate_ranks(
            metric_records
        )

        ranked.insert(
            0,
            "Bootstrap_Iteration",
            repetition,
        )

        ranked.insert(
            1,
            "Random_State",
            RANDOM_STATE,
        )

        records.extend(
            ranked.to_dict(orient="records")
        )

        if (
            repetition % 100 == 0
            or repetition == BOOTSTRAP_REPETITIONS
        ):
            print(
                f"Completed {repetition}/"
                f"{BOOTSTRAP_REPETITIONS} repetitions"
            )

    bootstrap_results = pd.DataFrame(records)

    expected_rows = (
        BOOTSTRAP_REPETITIONS
        * EXPECTED_ELIGIBLE_GROUPS
    )

    if len(bootstrap_results) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} bootstrap records, "
            f"found {len(bootstrap_results)}."
        )

    return bootstrap_results


# ---------------------------------------------------------------------
# RANK STABILITY SUMMARY
# ---------------------------------------------------------------------

def calculate_rank_summary(
    bootstrap_results,
    baseline_ranking,
):
    """Summarize metric-wise and composite ranking stability."""

    alpha = 1 - CONFIDENCE_LEVEL

    lower_percentile = (
        alpha / 2
    ) * 100

    upper_percentile = (
        1 - alpha / 2
    ) * 100

    baseline_lookup = baseline_ranking.set_index(
        "Intersectional_Group"
    )

    summary_rows = []

    for group_name, group_data in bootstrap_results.groupby(
        "Intersectional_Group",
        sort=False,
    ):

        baseline_row = baseline_lookup.loc[
            group_name
        ]

        for metric, rank_column in METRICS.items():

            values = group_data[
                rank_column
            ].to_numpy(dtype=float)

            summary_rows.append(
                {
                    "Intersectional_Group": group_name,
                    "Ranking_Metric": rank_column,
                    "Underlying_Metric": metric,
                    "Baseline_Rank": float(
                        baseline_row[rank_column]
                    ),
                    "Bootstrap_Mean_Rank": float(
                        np.mean(values)
                    ),
                    "Bootstrap_Median_Rank": float(
                        np.median(values)
                    ),
                    "Bootstrap_Rank_Std": float(
                        np.std(values, ddof=1)
                    ),
                    "Rank_CI_Lower": float(
                        np.percentile(
                            values,
                            lower_percentile,
                        )
                    ),
                    "Rank_CI_Upper": float(
                        np.percentile(
                            values,
                            upper_percentile,
                        )
                    ),
                    "Top_1_Frequency": float(
                        np.mean(values == 1) * 100
                    ),
                    "Top_3_Frequency": float(
                        np.mean(values <= 3) * 100
                    ),
                    "Bottom_1_Frequency": float(
                        np.mean(
                            values == EXPECTED_ELIGIBLE_GROUPS
                        ) * 100
                    ),
                    "Bottom_3_Frequency": float(
                        np.mean(
                            values >= EXPECTED_ELIGIBLE_GROUPS - 2
                        ) * 100
                    ),
                    "Bootstrap_Repetitions": len(values),
                    "Confidence_Level": CONFIDENCE_LEVEL,
                }
            )

        composite_values = group_data[
            "Composite_Rank"
        ].to_numpy(dtype=float)

        summary_rows.append(
            {
                "Intersectional_Group": group_name,
                "Ranking_Metric": "Composite_Rank",
                "Underlying_Metric": "Mean of four metric ranks",
                "Baseline_Rank": float(
                    baseline_row["Composite_Rank"]
                ),
                "Bootstrap_Mean_Rank": float(
                    np.mean(composite_values)
                ),
                "Bootstrap_Median_Rank": float(
                    np.median(composite_values)
                ),
                "Bootstrap_Rank_Std": float(
                    np.std(
                        composite_values,
                        ddof=1,
                    )
                ),
                "Rank_CI_Lower": float(
                    np.percentile(
                        composite_values,
                        lower_percentile,
                    )
                ),
                "Rank_CI_Upper": float(
                    np.percentile(
                        composite_values,
                        upper_percentile,
                    )
                ),
                "Top_1_Frequency": float(
                    np.mean(composite_values == 1) * 100
                ),
                "Top_3_Frequency": float(
                    np.mean(composite_values <= 3) * 100
                ),
                "Bottom_1_Frequency": float(
                    np.mean(
                        composite_values
                        == EXPECTED_ELIGIBLE_GROUPS
                    ) * 100
                ),
                "Bottom_3_Frequency": float(
                    np.mean(
                        composite_values
                        >= EXPECTED_ELIGIBLE_GROUPS - 2
                    ) * 100
                ),
                "Bootstrap_Repetitions": len(composite_values),
                "Confidence_Level": CONFIDENCE_LEVEL,
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.sort_values(
        [
            "Ranking_Metric",
            "Bootstrap_Mean_Rank",
            "Intersectional_Group",
        ],
        inplace=True,
    )

    summary.reset_index(
        drop=True,
        inplace=True,
    )

    return summary


# ---------------------------------------------------------------------
# AUDIT
# ---------------------------------------------------------------------

def create_audit_report(
    results,
    eligible_groups,
    eligibility_audit,
    baseline,
    baseline_ranking,
    bootstrap_results,
    summary,
):
    """Create reproducibility and validation audit records."""

    audit_rows = []

    def add_check(
        check_name,
        observed_value,
        expected_value,
        passed,
        description,
    ):
        audit_rows.append(
            {
                "Check": check_name,
                "Observed_Value": observed_value,
                "Expected_Value": expected_value,
                "Passed": bool(passed),
                "Description": description,
            }
        )

    add_check(
        "Validation prediction source",
        str(PREDICTIONS_PATH),
        str(PREDICTIONS_PATH),
        True,
        "Only saved validation predictions are used.",
    )

    add_check(
        "Independent test set access",
        "Not accessed",
        "Not accessed",
        True,
        "No independent test predictions or labels are loaded.",
    )

    add_check(
        "Validation applicant count",
        len(results),
        49202,
        len(results) == 49202,
        "Expected validation prediction population.",
    )

    add_check(
        "Eligible subgroup count",
        len(eligible_groups),
        EXPECTED_ELIGIBLE_GROUPS,
        len(eligible_groups) == EXPECTED_ELIGIBLE_GROUPS,
        "Existing gender-age eligibility criteria.",
    )

    add_check(
        "Bootstrap repetition count",
        bootstrap_results["Bootstrap_Iteration"].nunique(),
        BOOTSTRAP_REPETITIONS,
        (
            bootstrap_results["Bootstrap_Iteration"].nunique()
            == BOOTSTRAP_REPETITIONS
        ),
        "All configured bootstrap repetitions completed.",
    )

    expected_rows = (
        BOOTSTRAP_REPETITIONS
        * EXPECTED_ELIGIBLE_GROUPS
    )

    add_check(
        "Bootstrap record count",
        len(bootstrap_results),
        expected_rows,
        len(bootstrap_results) == expected_rows,
        "One record per subgroup per bootstrap repetition.",
    )

    duplicate_count = int(
        bootstrap_results.duplicated(
            [
                "Bootstrap_Iteration",
                "Intersectional_Group",
            ]
        ).sum()
    )

    add_check(
        "Unique repetition-group combinations",
        duplicate_count,
        0,
        duplicate_count == 0,
        "No duplicate subgroup records per repetition.",
    )

    rank_checks_passed = True

    for _, frame in bootstrap_results.groupby(
        "Bootstrap_Iteration"
    ):

        if len(frame) != EXPECTED_ELIGIBLE_GROUPS:
            rank_checks_passed = False
            break

        for rank_column in RANK_COLUMNS:

            expected_mean = (
                EXPECTED_ELIGIBLE_GROUPS + 1
            ) / 2

            if not np.isclose(
                frame[rank_column].mean(),
                expected_mean,
            ):
                rank_checks_passed = False
                break

        if not rank_checks_passed:
            break

    add_check(
        "Per-repetition rank consistency",
        rank_checks_passed,
        True,
        rank_checks_passed,
        "Metric ranks are calculated across all 11 subgroups.",
    )

    metric_values_valid = True

    for metric in METRICS:

        values = bootstrap_results[metric]

        if (
            not np.isfinite(values).all()
            or not values.between(0, 1).all()
        ):
            metric_values_valid = False
            break

    add_check(
        "Bootstrap metric validity",
        metric_values_valid,
        True,
        metric_values_valid,
        "All four calibration metrics are finite and in [0, 1].",
    )

    # Four metric rankings + one composite ranking = five rows per group.
    expected_summary_rows = (
        EXPECTED_ELIGIBLE_GROUPS
        * (len(METRICS) + 1)
    )

    add_check(
        "Summary record count",
        len(summary),
        expected_summary_rows,
        len(summary) == expected_summary_rows,
        "Four metric rankings and one composite ranking per subgroup.",
    )

    add_check(
        "Eligibility audit population",
        len(eligibility_audit),
        len(GENDER_ORDER) * len(AGE_GROUP_ORDER),
        (
            len(eligibility_audit)
            == len(GENDER_ORDER) * len(AGE_GROUP_ORDER)
        ),
        "All gender-age combinations are audited.",
    )

    add_check(
        "Baseline calibration records",
        len(baseline),
        EXPECTED_ELIGIBLE_GROUPS + 1,
        len(baseline) == EXPECTED_ELIGIBLE_GROUPS + 1,
        "Baseline contains 11 eligible subgroups and Overall.",
    )

    add_check(
        "Baseline ranking records",
        len(baseline_ranking),
        EXPECTED_ELIGIBLE_GROUPS,
        len(baseline_ranking) == EXPECTED_ELIGIBLE_GROUPS,
        "Existing subgroup ranking is used as reference.",
    )

    return pd.DataFrame(audit_rows)


# ---------------------------------------------------------------------
# OUTPUT VALIDATION
# ---------------------------------------------------------------------

def validate_outputs(
    bootstrap_results,
    summary,
    audit,
):
    """Validate all generated output tables."""

    if bootstrap_results.empty:
        raise ValueError("Bootstrap output is empty.")

    if summary.empty:
        raise ValueError("Summary output is empty.")

    if audit.empty:
        raise ValueError("Audit output is empty.")

    if not audit["Passed"].all():
        failed = audit.loc[
            ~audit["Passed"],
            "Check",
        ].tolist()

        raise ValueError(
            f"Audit checks failed: {failed}"
        )

    required_summary_columns = [
        "Intersectional_Group",
        "Ranking_Metric",
        "Bootstrap_Mean_Rank",
        "Bootstrap_Rank_Std",
        "Rank_CI_Lower",
        "Rank_CI_Upper",
    ]

    missing = [
        column
        for column in required_summary_columns
        if column not in summary.columns
    ]

    if missing:
        raise ValueError(
            f"Missing summary columns: {missing}"
        )

    if not np.isfinite(
        summary["Bootstrap_Mean_Rank"]
    ).all():
        raise ValueError("Invalid bootstrap mean ranks.")

    if (
        summary["Rank_CI_Lower"]
        > summary["Rank_CI_Upper"]
    ).any():
        raise ValueError("Invalid rank confidence intervals.")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    print("=" * 75)
    print("INTERSECTIONAL CALIBRATION RANKING STABILITY ANALYSIS")
    print("=" * 75)

    print("\nLoading validation predictions and demographics...")

    results = load_validation_data()

    print(
        f"Validation applicants loaded: {len(results):,}"
    )

    print("Independent test predictions are not accessed.")

    eligible_groups, eligibility_audit = (
        create_eligible_groups(results)
    )

    print(
        f"\nEligible intersectional subgroups: "
        f"{len(eligible_groups)}"
    )

    print("\nLoading and validating existing baseline reports...")

    baseline, baseline_ranking = (
        load_and_validate_baseline(
            eligible_groups
        )
    )

    print("Baseline calibration and ranking validated.")

    bootstrap_results = run_bootstrap(
        eligible_groups
    )

    print("\nCalculating ranking stability summaries...")

    summary = calculate_rank_summary(
        bootstrap_results,
        baseline_ranking,
    )

    print("\nCreating audit report...")

    audit = create_audit_report(
        results,
        eligible_groups,
        eligibility_audit,
        baseline,
        baseline_ranking,
        bootstrap_results,
        summary,
    )

    validate_outputs(
        bootstrap_results,
        summary,
        audit,
    )

    BOOTSTRAP_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    bootstrap_results.to_csv(
        BOOTSTRAP_OUTPUT_PATH,
        index=False,
    )

    summary.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 75)
    print("BOOTSTRAP RANKING STABILITY SUMMARY")
    print("=" * 75)

    composite_summary = summary[
        summary["Ranking_Metric"] == "Composite_Rank"
    ].sort_values(
        "Bootstrap_Mean_Rank"
    )

    display_columns = [
        "Intersectional_Group",
        "Baseline_Rank",
        "Bootstrap_Mean_Rank",
        "Bootstrap_Rank_Std",
        "Rank_CI_Lower",
        "Rank_CI_Upper",
        "Top_1_Frequency",
        "Top_3_Frequency",
        "Bottom_1_Frequency",
    ]

    print(
        composite_summary[
            display_columns
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("AUDIT RESULTS")
    print("=" * 75)

    print(
        audit[
            [
                "Check",
                "Passed",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print(f"1. {BOOTSTRAP_OUTPUT_PATH}")
    print(f"2. {SUMMARY_OUTPUT_PATH}")
    print(f"3. {AUDIT_OUTPUT_PATH}")

    print("\nAll audit checks passed.")
    print("Validation-only bootstrap ranking analysis completed.")


if __name__ == "__main__":
    main()
