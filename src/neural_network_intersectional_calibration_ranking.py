
"""Rank and compare intersectional neural-network calibration performance."""

from pathlib import Path

import numpy as np
import pandas as pd

from neural_network_intersectional_calibration import (
    create_intersectional_groups,
    load_validation_data,
)


RANKING_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_audit.csv"
)

COMPARISON_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_comparison.csv"
)

METRICS = {
    "Brier_Score": "Brier_Rank",
    "Expected_Calibration_Error": "ECE_Rank",
    "Maximum_Calibration_Error": "MCE_Rank",
    "Absolute_Calibration_Gap": "Calibration_Gap_Rank",
}

TOLERANCE = 1e-10


def load_baseline_calibration():
    """Load existing baseline calibration results."""

    path = Path(
        "reports/neural_network_intersectional_calibration.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Baseline calibration report not found: {path}"
        )

    baseline = pd.read_csv(path)

    required_columns = [
        "Intersectional_Group",
        "Applicant_Count",
        "Actual_Default_Support",
        "Actual_Non_Default_Support",
        *METRICS.keys(),
        "Mean_Predicted_Probability",
        "Observed_Default_Rate",
        "Calibration_Gap",
    ]

    missing = [
        column
        for column in required_columns
        if column not in baseline.columns
    ]

    if missing:
        raise ValueError(
            f"Missing baseline columns: {missing}"
        )

    if baseline["Intersectional_Group"].duplicated().any():
        raise ValueError(
            "Duplicate populations in baseline calibration report."
        )

    if "Overall" not in baseline["Intersectional_Group"].values:
        raise ValueError(
            "Overall population missing from baseline report."
        )

    return baseline


def validate_baseline_groups(baseline, eligible_groups):
    """Ensure baseline and current eligibility definitions agree."""

    expected_groups = {
        group_name
        for group_name, _ in eligible_groups
    }

    baseline_groups = set(
        baseline.loc[
            baseline["Intersectional_Group"] != "Overall",
            "Intersectional_Group",
        ]
    )

    if expected_groups != baseline_groups:
        raise ValueError(
            "Eligible groups do not match baseline report. "
            f"Expected: {sorted(expected_groups)}; "
            f"found: {sorted(baseline_groups)}"
        )

    if len(expected_groups) != 11:
        raise ValueError(
            f"Expected 11 eligible subgroups, found {len(expected_groups)}."
        )


def validate_metrics(data):
    """Validate metric values before calculating ranks."""

    for metric in METRICS:
        values = pd.to_numeric(
            data[metric],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {metric}."
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative values found in {metric}."
            )

    if not data["Brier_Score"].between(0, 1).all():
        raise ValueError(
            "Brier scores must be between 0 and 1."
        )

    for metric in [
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Absolute_Calibration_Gap",
    ]:
        if not data[metric].between(0, 1).all():
            raise ValueError(
                f"{metric} must be between 0 and 1."
            )


def create_ranking(baseline, eligible_groups):
    """Create ascending metric rankings for eligible subgroups."""

    eligible_names = [
        group_name
        for group_name, _ in eligible_groups
    ]

    ranking = baseline[
        baseline["Intersectional_Group"].isin(eligible_names)
    ].copy()

    if len(ranking) != len(eligible_names):
        raise ValueError(
            "Mismatch between eligible groups and baseline records."
        )

    validate_metrics(ranking)

    # Lower metric values indicate better performance.
    for metric, rank_column in METRICS.items():
        ranking[rank_column] = ranking[metric].rank(
            method="average",
            ascending=True,
        )

    rank_columns = list(METRICS.values())

    ranking["Mean_Rank"] = ranking[
        rank_columns
    ].mean(axis=1)

    ranking["Composite_Rank"] = ranking[
        "Mean_Rank"
    ].rank(
        method="average",
        ascending=True,
    )

    ranking["Best_Metric_Count"] = (
        ranking[rank_columns] == 1
    ).sum(axis=1)

    ranking["Worst_Metric_Count"] = (
        ranking[rank_columns] == len(ranking)
    ).sum(axis=1)

    ranking.sort_values(
        ["Composite_Rank", "Intersectional_Group"],
        ascending=[True, True],
        inplace=True,
    )

    ranking.reset_index(drop=True, inplace=True)

    ranking.insert(
        0,
        "Overall_Subgroup_Rank",
        np.arange(1, len(ranking) + 1),
    )

    ranking["Ranking_Method"] = (
        "Ascending metric ranks; average of four metric ranks"
    )

    return ranking


def create_overall_comparison(ranking, baseline):
    """Compare subgroup metrics with the overall population."""

    overall = baseline.loc[
        baseline["Intersectional_Group"] == "Overall"
    ].iloc[0]

    comparison = ranking[
        [
            "Intersectional_Group",
            "Applicant_Count",
            "Actual_Default_Support",
            "Actual_Non_Default_Support",
            *METRICS.keys(),
        ]
    ].copy()

    metric_columns = list(METRICS.keys())

    for metric in metric_columns:
        overall_value = float(overall[metric])

        comparison[f"Overall_{metric}"] = overall_value

        comparison[f"Difference_From_Overall_{metric}"] = (
            comparison[metric] - overall_value
        )

        comparison[f"Relative_Difference_{metric}_Percent"] = (
            np.where(
                abs(overall_value) > TOLERANCE,
                (
                    comparison[metric] - overall_value
                ) / overall_value * 100,
                np.nan,
            )
        )

    comparison.sort_values(
        "Intersectional_Group",
        inplace=True,
    )

    comparison.reset_index(drop=True, inplace=True)

    return comparison


def create_audit_report(
    results,
    eligible_groups,
    audit_rows,
    ranking,
):
    """Create an audit report for population eligibility and ranking."""

    eligible_names = {
        group_name
        for group_name, _ in eligible_groups
    }

    ranking_lookup = ranking.set_index(
        "Intersectional_Group"
    )["Composite_Rank"].to_dict()

    audit = pd.DataFrame(audit_rows)

    audit["Eligible_For_Ranking"] = (
        audit["Group"].isin(eligible_names)
    )

    audit["Composite_Rank"] = audit["Group"].map(
        ranking_lookup
    )

    audit["Validation_Applicants_Total"] = len(results)

    audit["Independent_Test_Accessed"] = False

    return audit


def validate_outputs(ranking, comparison, audit):
    """Validate output dimensions, ranks, and population coverage."""

    if len(ranking) != 11:
        raise ValueError(
            f"Expected 11 ranking records, found {len(ranking)}."
        )

    if len(comparison) != 11:
        raise ValueError(
            "Overall comparison must contain 11 subgroups."
        )

    if ranking["Intersectional_Group"].duplicated().any():
        raise ValueError(
            "Duplicate subgroup ranking records."
        )

    if ranking["Overall_Subgroup_Rank"].tolist() != list(
        range(1, 12)
    ):
        raise ValueError(
            "Subgroup ranks must range from 1 to 11."
        )

    if ranking["Composite_Rank"].isna().any():
        raise ValueError(
            "Missing composite ranks."
        )

    if audit["Eligible_For_Ranking"].sum() != 11:
        raise ValueError(
            "Audit eligibility count does not match ranking."
        )

    if not audit["Independent_Test_Accessed"].eq(False).all():
        raise ValueError(
            "Independent test access audit failed."
        )


def main():
    """Run intersectional calibration subgroup ranking."""

    print("=" * 75)
    print("INTERSECTIONAL CALIBRATION SUBGROUP RANKING")
    print("=" * 75)

    # Load saved validation predictions and demographics.
    results = load_validation_data()

    print(
        f"\nValidation applicants loaded: {len(results):,}"
    )

    print(
        "Independent test predictions are not accessed."
    )

    # Reuse the original subgroup eligibility rules.
    eligible_groups, audit_rows = create_intersectional_groups(
        results
    )

    print(
        f"\nEligible intersectional subgroups: {len(eligible_groups)}"
    )

    baseline = load_baseline_calibration()

    validate_baseline_groups(
        baseline,
        eligible_groups,
    )

    ranking = create_ranking(
        baseline,
        eligible_groups,
    )

    comparison = create_overall_comparison(
        ranking,
        baseline,
    )

    audit = create_audit_report(
        results,
        eligible_groups,
        audit_rows,
        ranking,
    )

    validate_outputs(
        ranking,
        comparison,
        audit,
    )

    # Save reports.
    RANKING_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking.to_csv(
        RANKING_OUTPUT_PATH,
        index=False,
    )

    comparison.to_csv(
        COMPARISON_OUTPUT_PATH,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\nComposite subgroup ranking:")

    print(
        ranking[
            [
                "Overall_Subgroup_Rank",
                "Intersectional_Group",
                "Brier_Rank",
                "ECE_Rank",
                "MCE_Rank",
                "Calibration_Gap_Rank",
                "Mean_Rank",
                "Composite_Rank",
            ]
        ].to_string(index=False)
    )

    print("\nBest calibrated subgroup:")
    print(
        ranking.iloc[0]["Intersectional_Group"]
    )

    print("\nWorst calibrated subgroup:")
    print(
        ranking.iloc[-1]["Intersectional_Group"]
    )

    print("\nSaved reports:")
    print(RANKING_OUTPUT_PATH)
    print(COMPARISON_OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print("\nOutput dimensions:")
    print(f"Ranking: {ranking.shape}")
    print(f"Comparison: {comparison.shape}")
    print(f"Audit: {audit.shape}")

    print("\nAll ranking validations passed.")
    print(
        "Independent test predictions were not accessed."
    )


if __name__ == "__main__":
    main()
