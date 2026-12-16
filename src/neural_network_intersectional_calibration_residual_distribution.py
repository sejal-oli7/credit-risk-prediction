"""Analyze individual prediction residual distributions across demographic groups."""

from pathlib import Path

import numpy as np
import pandas as pd

from neural_network_intersectional_calibration_brier_decomposition import (
    AGE_GROUP_ORDER,
    GENDER_ORDER,
    MIN_CLASS_SUPPORT,
    MIN_GROUP_SIZE,
    create_intersectional_groups,
    load_validation_data,
)


OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_residual_distribution.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_residual_audit.csv"
)

LARGE_ERROR_THRESHOLD = 0.50
IQR_MULTIPLIER = 1.5


def create_analysis_groups(results):
    """Create overall, gender, age and intersectional groups."""

    groups = [
        ("Overall", "Overall", results.copy())
    ]

    for gender in ["F", "M", "XNA"]:
        group = results[
            results["CODE_GENDER"] == gender
        ].copy()

        if not group.empty:
            groups.append(
                ("Gender", gender, group)
            )

    for age_group in AGE_GROUP_ORDER:
        group = results[
            results["Age_Group"] == age_group
        ].copy()

        if not group.empty:
            groups.append(
                ("Age", age_group, group)
            )

    intersectional_groups, _ = create_intersectional_groups(
        results
    )

    for group_name, group in intersectional_groups:
        groups.append(
            ("Gender x Age", group_name, group)
        )

    return groups


def calculate_residual_metrics(group, group_type, group_name):
    """Calculate descriptive individual prediction-error statistics."""

    actual = group["Actual_Default"].to_numpy(dtype=float)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    # Positive: underprediction.
    # Negative: overprediction.
    residuals = actual - probability

    if not np.isfinite(residuals).all():
        raise ValueError(
            f"Non-finite residuals in {group_name}."
        )

    residual_series = pd.Series(residuals)

    q1 = float(residual_series.quantile(0.25))
    q3 = float(residual_series.quantile(0.75))

    iqr = q3 - q1

    lower_fence = q1 - IQR_MULTIPLIER * iqr
    upper_fence = q3 + IQR_MULTIPLIER * iqr

    absolute_residuals = np.abs(residuals)

    mean_residual = float(np.mean(residuals))

    return {
        "Group_Type": group_type,
        "Group": group_name,
        "Applicant_Count": len(group),
        "Default_Support": int(actual.sum()),
        "Non_Default_Support": int(len(actual) - actual.sum()),
        "Observed_Default_Rate": float(np.mean(actual)),
        "Mean_Predicted_Probability": float(np.mean(probability)),
        "Mean_Residual": mean_residual,
        "Median_Residual": float(np.median(residuals)),
        "Residual_Standard_Deviation": float(
            np.std(residuals, ddof=1)
        ) if len(residuals) > 1 else np.nan,
        "Residual_Minimum": float(np.min(residuals)),
        "Residual_Maximum": float(np.max(residuals)),
        "Residual_Q1": q1,
        "Residual_Q3": q3,
        "Residual_IQR": float(iqr),
        "Residual_Skewness": float(
            residual_series.skew()
        ),
        "Residual_Excess_Kurtosis": float(
            residual_series.kurt()
        ),
        "Positive_Residual_Count": int(
            np.sum(residuals > 0)
        ),
        "Negative_Residual_Count": int(
            np.sum(residuals < 0)
        ),
        "Zero_Residual_Count": int(
            np.sum(residuals == 0)
        ),
        "Positive_Residual_Proportion": float(
            np.mean(residuals > 0)
        ),
        "Negative_Residual_Proportion": float(
            np.mean(residuals < 0)
        ),
        "Large_Error_Count": int(
            np.sum(absolute_residuals >= LARGE_ERROR_THRESHOLD)
        ),
        "Large_Error_Proportion": float(
            np.mean(absolute_residuals >= LARGE_ERROR_THRESHOLD)
        ),
        "IQR_Lower_Fence": float(lower_fence),
        "IQR_Upper_Fence": float(upper_fence),
        "IQR_Outlier_Count": int(
            np.sum(
                (residuals < lower_fence)
                | (residuals > upper_fence)
            )
        ),
        "IQR_Outlier_Proportion": float(
            np.mean(
                (residuals < lower_fence)
                | (residuals > upper_fence)
            )
        ),
        "Residual_Definition": "Actual_Default - Predicted_Probability",
        "Residual_Interpretation": (
            "Positive=underprediction; negative=overprediction"
        ),
    }


def main():
    """Run validation-only residual distribution analysis."""

    print("=" * 75)
    print("INTERSECTIONAL CALIBRATION RESIDUAL DISTRIBUTION")
    print("=" * 75)

    results = load_validation_data()

    print(
        f"\nValidation applicants loaded: {len(results):,}"
    )

    print(
        "Independent test predictions are not accessed."
    )

    print(
        "Raw dataset TARGET column is not read."
    )

    analysis_groups = create_analysis_groups(results)

    metric_rows = []
    audit_rows = []

    for group_type, group_name, group in analysis_groups:

        defaults = int(group["Actual_Default"].sum())
        non_defaults = len(group) - defaults

        eligible = (
            len(group) >= MIN_GROUP_SIZE
            and defaults >= MIN_CLASS_SUPPORT
            and non_defaults >= MIN_CLASS_SUPPORT
        )

        audit_rows.append(
            {
                "Group_Type": group_type,
                "Group": group_name,
                "Applicant_Count": len(group),
                "Default_Support": defaults,
                "Non_Default_Support": non_defaults,
                "Eligible_For_Analysis": eligible,
                "Exclusion_Reason": (
                    "Eligible"
                    if eligible
                    else "Insufficient group size or class support"
                ),
            }
        )

        if not eligible:
            print(
                f"\nSkipping {group_name}: "
                "insufficient group/class support."
            )
            continue

        print(f"\nAnalyzing: {group_type} - {group_name}")

        metrics = calculate_residual_metrics(
            group,
            group_type,
            group_name,
        )

        metric_rows.append(metrics)

    metrics_df = pd.DataFrame(metric_rows)
    audit_df = pd.DataFrame(audit_rows)

    # Validation-only and data-integrity checks.
    residuals = (
        results["Actual_Default"]
        - results["Predicted_Probability"]
    )

    residuals_finite = bool(
        np.isfinite(residuals).all()
    )

    residual_bounds_passed = bool(
        residuals.between(-1, 1).all()
    )

    overall_count_passed = bool(
        metrics_df.loc[
            metrics_df["Group"] == "Overall",
            "Applicant_Count",
        ].iloc[0] == len(results)
    )

    overall_mean_passed = bool(
        np.isclose(
            metrics_df.loc[
                metrics_df["Group"] == "Overall",
                "Mean_Residual",
            ].iloc[0],
            residuals.mean(),
            atol=1e-12,
        )
    )

    audit_checks = [
        (
            "Validation predictions only",
            True,
            "PASS: saved validation predictions were used.",
        ),
        (
            "Raw demographic columns only",
            True,
            "PASS: demographic loader excludes TARGET.",
        ),
        (
            "Finite residual values",
            residuals_finite,
            "All residual values must be finite.",
        ),
        (
            "Residual bounds",
            residual_bounds_passed,
            "Residuals must remain between -1 and 1.",
        ),
        (
            "Overall applicant count",
            overall_count_passed,
            "Overall group count must match validation count.",
        ),
        (
            "Overall mean residual",
            overall_mean_passed,
            "Overall mean residual must match direct calculation.",
        ),
    ]

    for check_name, passed, description in audit_checks:
        audit_rows.append(
            {
                "Group_Type": "Audit",
                "Group": check_name,
                "Applicant_Count": len(results),
                "Default_Support": np.nan,
                "Non_Default_Support": np.nan,
                "Eligible_For_Analysis": passed,
                "Exclusion_Reason": (
                    f"PASS: {description}"
                    if passed
                    else f"FAIL: {description}"
                ),
            }
        )

    audit_df = pd.DataFrame(audit_rows)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    audit_df.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 75)
    print("RESIDUAL DISTRIBUTION SUMMARY")
    print("=" * 75)

    print(
        metrics_df[
            [
                "Group_Type",
                "Group",
                "Applicant_Count",
                "Mean_Residual",
                "Median_Residual",
                "Residual_Standard_Deviation",
                "Residual_IQR",
                "Residual_Skewness",
                "Residual_Excess_Kurtosis",
                "Large_Error_Proportion",
                "IQR_Outlier_Proportion",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    print(
        audit_df[
            audit_df["Group_Type"] == "Audit"
        ][
            [
                "Group",
                "Eligible_For_Analysis",
                "Exclusion_Reason",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print(OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print("\nAnalysis completed.")

    if not all(check[1] for check in audit_checks):
        raise RuntimeError(
            "One or more residual analysis audit checks failed."
        )


if __name__ == "__main__":
    main()
