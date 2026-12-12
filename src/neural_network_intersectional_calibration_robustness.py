
"""Analyze robustness of intersectional calibration across bin configurations."""

from pathlib import Path

import numpy as np
import pandas as pd

from neural_network_intersectional_calibration import (
    load_validation_data,
    create_intersectional_groups,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_robustness.csv"
)

RELIABILITY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_robustness_reliability.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_robustness_audit.csv"
)

BIN_CONFIGURATIONS = [5, 10, 15, 20]
BASELINE_BINS = 10

TOLERANCE = 1e-10


# ---------------------------------------------------------
# Calibration metric calculation
# ---------------------------------------------------------

def calculate_metrics(group, number_of_bins):
    """Calculate calibration metrics using a specified bin count."""

    actual = group["Actual_Default"].to_numpy(dtype=int)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if len(actual) == 0:
        raise ValueError("Cannot calculate metrics for an empty group.")

    if number_of_bins <= 0:
        raise ValueError("Number of bins must be positive.")

    # Bin-independent metrics.
    brier_score = float(
        np.mean((probability - actual) ** 2)
    )

    mean_probability = float(np.mean(probability))
    observed_rate = float(np.mean(actual))

    calibration_gap = (
        mean_probability - observed_rate
    )

    # Equal-width probability bins.
    bin_edges = np.linspace(
        0.0,
        1.0,
        number_of_bins + 1,
    )

    bin_indices = np.digitize(
        probability,
        bin_edges[1:-1],
        right=False,
    )

    reliability_rows = []

    absolute_errors = []
    bin_weights = []
    bin_populations = []

    for bin_index in range(number_of_bins):

        mask = bin_indices == bin_index

        bin_actual = actual[mask]
        bin_probability = probability[mask]

        bin_count = len(bin_actual)

        if bin_count == 0:
            mean_bin_probability = np.nan
            observed_bin_rate = np.nan
            bin_gap = np.nan

        else:
            mean_bin_probability = float(
                np.mean(bin_probability)
            )

            observed_bin_rate = float(
                np.mean(bin_actual)
            )

            bin_gap = (
                mean_bin_probability
                - observed_bin_rate
            )

            absolute_errors.append(abs(bin_gap))

            bin_weights.append(
                bin_count / len(group)
            )

            bin_populations.append(bin_count)

        reliability_rows.append(
            {
                "Probability_Bin": (
                    f"{bin_edges[bin_index]:.4f}-"
                    f"{bin_edges[bin_index + 1]:.4f}"
                ),
                "Bin_Index": bin_index,
                "Bin_Lower_Bound": bin_edges[bin_index],
                "Bin_Upper_Bound": bin_edges[bin_index + 1],
                "Applicant_Count": bin_count,
                "Mean_Predicted_Probability": (
                    mean_bin_probability
                ),
                "Observed_Default_Rate": observed_bin_rate,
                "Calibration_Gap": bin_gap,
                "Absolute_Calibration_Gap": (
                    abs(bin_gap)
                    if bin_count > 0
                    else np.nan
                ),
            }
        )

    # ECE: weighted average of absolute bin calibration errors.
    ece = float(
        np.sum(
            np.array(bin_weights)
            * np.array(absolute_errors)
        )
    )

    # MCE: maximum absolute error among non-empty bins.
    mce = float(np.max(absolute_errors))

    non_empty_bins = len(bin_populations)
    empty_bins = number_of_bins - non_empty_bins

    metrics = {
        "Applicant_Count": len(group),
        "Actual_Default_Support": int(actual.sum()),
        "Actual_Non_Default_Support": int(
            len(actual) - actual.sum()
        ),
        "Brier_Score": brier_score,
        "Mean_Predicted_Probability": mean_probability,
        "Observed_Default_Rate": observed_rate,
        "Calibration_Gap": calibration_gap,
        "Expected_Calibration_Error": ece,
        "Maximum_Calibration_Error": mce,
        "Number_Of_Bins": number_of_bins,
        "Non_Empty_Bins": non_empty_bins,
        "Empty_Bins": empty_bins,
        "Mean_Applicants_Per_Non_Empty_Bin": float(
            np.mean(bin_populations)
        ),
        "Minimum_Bin_Population": int(
            np.min(bin_populations)
        ),
        "Maximum_Bin_Population": int(
            np.max(bin_populations)
        ),
    }

    return metrics, reliability_rows


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------

def main():
    """Run validation-only calibration robustness analysis."""

    print("=" * 75)
    print("INTERSECTIONAL CALIBRATION ROBUSTNESS ANALYSIS")
    print("=" * 75)

    results = load_validation_data()

    print(
        f"\nValidation applicants loaded: {len(results):,}"
    )

    print(
        "Independent test predictions are not accessed."
    )

    intersectional_groups, audit_rows = (
        create_intersectional_groups(results)
    )

    # Include the full validation population.
    groups = [("Overall", results)]

    groups.extend(intersectional_groups)

    print(
        f"\nPopulation groups evaluated: {len(groups)}"
    )

    print(
        f"Bin configurations: {BIN_CONFIGURATIONS}"
    )

    calibration_rows = []
    reliability_rows = []

    # Evaluate every group with every bin configuration.
    for number_of_bins in BIN_CONFIGURATIONS:

        print(
            f"\nEvaluating {number_of_bins} probability bins..."
        )

        for group_name, group in groups:

            metrics, reliability = calculate_metrics(
                group,
                number_of_bins,
            )

            metrics["Intersectional_Group"] = group_name

            calibration_rows.append(metrics)

            for row in reliability:

                row["Intersectional_Group"] = group_name
                row["Number_Of_Bins"] = number_of_bins

                reliability_rows.append(row)

    calibration_df = pd.DataFrame(calibration_rows)

    reliability_df = pd.DataFrame(reliability_rows)

    # -----------------------------------------------------
    # Compare each configuration with the 10-bin baseline.
    # -----------------------------------------------------

    comparison_columns = [
        "Brier_Score",
        "Mean_Predicted_Probability",
        "Observed_Default_Rate",
        "Calibration_Gap",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
    ]

    baseline_df = calibration_df[
        calibration_df["Number_Of_Bins"] == BASELINE_BINS
    ][
        ["Intersectional_Group"] + comparison_columns
    ].copy()

    baseline_df = baseline_df.rename(
        columns={
            column: f"Baseline_{column}"
            for column in comparison_columns
        }
    )

    calibration_df = calibration_df.merge(
        baseline_df,
        on="Intersectional_Group",
        how="left",
        validate="many_to_one",
    )

    for column in comparison_columns:

        baseline_column = f"Baseline_{column}"

        calibration_df[
            f"Absolute_Change_{column}"
        ] = (
            calibration_df[column]
            - calibration_df[baseline_column]
        ).abs()

    calibration_df["ECE_Relative_Change_Percent"] = (
        calibration_df[
            "Absolute_Change_Expected_Calibration_Error"
        ]
        / calibration_df["Baseline_Expected_Calibration_Error"].abs().clip(
            lower=TOLERANCE
        )
    ) * 100

    calibration_df["MCE_Relative_Change_Percent"] = (
        calibration_df[
            "Absolute_Change_Maximum_Calibration_Error"
        ]
        / calibration_df["Baseline_Maximum_Calibration_Error"].abs().clip(
            lower=TOLERANCE
        )
    ) * 100

    # -----------------------------------------------------
    # Validate bin-independent metrics.
    # -----------------------------------------------------

    invariant_columns = [
        "Brier_Score",
        "Mean_Predicted_Probability",
        "Observed_Default_Rate",
        "Calibration_Gap",
    ]

    for group_name, group in calibration_df.groupby(
        "Intersectional_Group"
    ):

        for column in invariant_columns:

            values = group[column].to_numpy(dtype=float)

            if not np.allclose(
                values,
                values[0],
                atol=TOLERANCE,
                rtol=0,
            ):
                raise ValueError(
                    f"{column} changed across bin configurations "
                    f"for {group_name}."
                )

    # -----------------------------------------------------
    # Validate output dimensions and reliability reports.
    # -----------------------------------------------------

    expected_calibration_rows = (
        len(groups) * len(BIN_CONFIGURATIONS)
    )

    if len(calibration_df) != expected_calibration_rows:
        raise ValueError(
            "Unexpected calibration robustness report size."
        )

    expected_reliability_rows = sum(
        len(groups) * number_of_bins
        for number_of_bins in BIN_CONFIGURATIONS
    )

    if len(reliability_df) != expected_reliability_rows:
        raise ValueError(
            "Unexpected reliability report size."
        )

    reliability_counts = reliability_df.groupby(
        ["Intersectional_Group", "Number_Of_Bins"]
    ).size()

    for number_of_bins in BIN_CONFIGURATIONS:

        selected_counts = reliability_counts.xs(
            number_of_bins,
            level="Number_Of_Bins",
        )

        if not selected_counts.eq(number_of_bins).all():
            raise ValueError(
                f"Reliability bin validation failed for "
                f"{number_of_bins} bins."
            )

    # Validate calibration metrics.
    finite_columns = [
        "Brier_Score",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Mean_Predicted_Probability",
        "Observed_Default_Rate",
    ]

    if not np.isfinite(
        calibration_df[finite_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite calibration metrics detected."
        )

    # -----------------------------------------------------
    # Audit report.
    # -----------------------------------------------------

    audit_df = pd.DataFrame(audit_rows)

    audit_df["Analysis"] = (
        "Calibration robustness across bin configurations"
    )

    audit_df["Independent_Test_Accessed"] = False

    # -----------------------------------------------------
    # Save reports.
    # -----------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    calibration_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    reliability_df.to_csv(
        RELIABILITY_OUTPUT_PATH,
        index=False,
    )

    audit_df.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # Display results.
    # -----------------------------------------------------

    print("\nCalibration robustness summary:")

    display_columns = [
        "Intersectional_Group",
        "Number_Of_Bins",
        "Brier_Score",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Non_Empty_Bins",
        "Empty_Bins",
    ]

    print(
        calibration_df[display_columns].to_string(
            index=False
        )
    )

    print("\nReport dimensions:")

    print(
        "Calibration robustness:",
        calibration_df.shape,
    )

    print(
        "Reliability details:",
        reliability_df.shape,
    )

    print(
        "Eligibility audit:",
        audit_df.shape,
    )

    print("\nSaved reports:")
    print(OUTPUT_PATH)
    print(RELIABILITY_OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print(
        "\nAll bin-independent metric checks passed."
    )

    print(
        "\nCalibration robustness analysis completed successfully."
    )


if __name__ == "__main__":
    main()
