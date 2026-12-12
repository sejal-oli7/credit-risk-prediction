"""Evaluate intersectional calibration bootstrap seed stability."""

from pathlib import Path

import numpy as np
import pandas as pd

from neural_network_intersectional_calibration_uncertainty import (
    BOOTSTRAP_REPETITIONS,
    CONFIDENCE_LEVEL,
    METRICS,
    calculate_metrics,
    create_eligible_groups,
    load_validation_data,
)


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ORIGINAL_RESULTS_PATH = Path(
    "reports/neural_network_intersectional_calibration_uncertainty.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_seed_stability.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_seed_stability_summary.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_seed_stability_audit.csv"
)


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

RANDOM_SEEDS = [21, 42, 100, 2026, 500]

EXPECTED_SEEDS = len(RANDOM_SEEDS)


# ---------------------------------------------------------
# BOOTSTRAP FUNCTION
# ---------------------------------------------------------

def bootstrap_group(
    group_name,
    group,
    random_generator,
    random_seed,
):
    """Calculate bootstrap confidence intervals for one seed."""

    actual = group["Actual_Default"].to_numpy(dtype=int)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    applicant_count = len(group)

    point_estimates = calculate_metrics(
        actual,
        probability,
    )

    bootstrap_values = {
        metric: np.empty(
            BOOTSTRAP_REPETITIONS,
            dtype=float,
        )
        for metric in METRICS
    }

    for repetition in range(BOOTSTRAP_REPETITIONS):

        sampled_indices = random_generator.integers(
            0,
            applicant_count,
            size=applicant_count,
        )

        sampled_actual = actual[sampled_indices]

        sampled_probability = probability[sampled_indices]

        sampled_metrics = calculate_metrics(
            sampled_actual,
            sampled_probability,
        )

        for metric in METRICS:

            bootstrap_values[metric][repetition] = (
                sampled_metrics[metric]
            )

    alpha = 1 - CONFIDENCE_LEVEL

    lower_percentile = 100 * (alpha / 2)

    upper_percentile = 100 * (1 - alpha / 2)

    rows = []

    for metric in METRICS:

        values = bootstrap_values[metric]

        lower_bound, upper_bound = np.percentile(
            values,
            [
                lower_percentile,
                upper_percentile,
            ],
        )

        rows.append(
            {
                "Random_Seed": random_seed,
                "Intersectional_Group": group_name,
                "Applicant_Count": applicant_count,
                "Metric": metric,
                "Point_Estimate": point_estimates[metric],
                "Confidence_Level": CONFIDENCE_LEVEL,
                "Bootstrap_Repetitions": BOOTSTRAP_REPETITIONS,
                "CI_Lower": float(lower_bound),
                "CI_Upper": float(upper_bound),
                "CI_Width": float(
                    upper_bound - lower_bound
                ),
                "Bootstrap_Standard_Error": float(
                    np.std(values, ddof=1)
                ),
                "Bootstrap_Method": "Percentile",
            }
        )

    return rows


# ---------------------------------------------------------
# SEED STABILITY SUMMARY
# ---------------------------------------------------------

def create_stability_summary(results_df):
    """Summarize variation in bootstrap intervals across seeds."""

    summary_rows = []

    grouped = results_df.groupby(
        [
            "Intersectional_Group",
            "Metric",
        ],
        sort=False,
    )

    for (group_name, metric), group in grouped:

        if group["Point_Estimate"].nunique() != 1:

            raise ValueError(
                f"Point estimates differ across seeds: "
                f"{group_name}, {metric}"
            )

        summary_rows.append(
            {
                "Intersectional_Group": group_name,
                "Applicant_Count": int(
                    group["Applicant_Count"].iloc[0]
                ),
                "Metric": metric,
                "Point_Estimate": float(
                    group["Point_Estimate"].iloc[0]
                ),
                "Number_Of_Seeds": len(group),
                "Mean_CI_Lower": float(
                    group["CI_Lower"].mean()
                ),
                "Std_CI_Lower": float(
                    group["CI_Lower"].std(ddof=1)
                ),
                "Min_CI_Lower": float(
                    group["CI_Lower"].min()
                ),
                "Max_CI_Lower": float(
                    group["CI_Lower"].max()
                ),
                "Mean_CI_Upper": float(
                    group["CI_Upper"].mean()
                ),
                "Std_CI_Upper": float(
                    group["CI_Upper"].std(ddof=1)
                ),
                "Min_CI_Upper": float(
                    group["CI_Upper"].min()
                ),
                "Max_CI_Upper": float(
                    group["CI_Upper"].max()
                ),
                "Mean_CI_Width": float(
                    group["CI_Width"].mean()
                ),
                "Std_CI_Width": float(
                    group["CI_Width"].std(ddof=1)
                ),
                "Min_CI_Width": float(
                    group["CI_Width"].min()
                ),
                "Max_CI_Width": float(
                    group["CI_Width"].max()
                ),
                "CI_Width_Range": float(
                    group["CI_Width"].max()
                    - group["CI_Width"].min()
                ),
                "Mean_Bootstrap_Standard_Error": float(
                    group["Bootstrap_Standard_Error"].mean()
                ),
                "Bootstrap_Repetitions_Per_Seed": (
                    BOOTSTRAP_REPETITIONS
                ),
                "Confidence_Level": CONFIDENCE_LEVEL,
            }
        )

    return pd.DataFrame(summary_rows)


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def validate_seed_results(
    results_df,
    summary_df,
    audit_df,
    expected_groups,
):
    """Validate experiment outputs and reproduce seed 42."""

    expected_populations = expected_groups + 1

    expected_rows = (
        EXPECTED_SEEDS
        * expected_populations
        * len(METRICS)
    )

    if len(results_df) != expected_rows:

        raise ValueError(
            f"Expected {expected_rows} detailed rows, "
            f"found {len(results_df)}."
        )

    if len(summary_df) != (
        expected_populations * len(METRICS)
    ):

        raise ValueError(
            "Unexpected seed stability summary size."
        )

    if len(audit_df) != expected_groups + 1:

        raise ValueError(
            "Unexpected eligibility audit size."
        )

    if set(results_df["Random_Seed"].unique()) != set(
        RANDOM_SEEDS
    ):

        raise ValueError("Unexpected random seeds detected.")

    if results_df.duplicated(
        [
            "Random_Seed",
            "Intersectional_Group",
            "Metric",
        ]
    ).any():

        raise ValueError("Duplicate seed-level records detected.")

    if not (
        results_df["CI_Lower"] <= results_df["CI_Upper"]
    ).all():

        raise ValueError("Invalid confidence interval bounds.")

    if not (
        results_df["CI_Width"] >= 0
    ).all():

        raise ValueError("Negative confidence interval width.")

    if not np.allclose(
        results_df["CI_Width"],
        results_df["CI_Upper"] - results_df["CI_Lower"],
        atol=1e-10,
    ):

        raise ValueError("Confidence interval width mismatch.")

    if not (
        results_df["Bootstrap_Repetitions"]
        == BOOTSTRAP_REPETITIONS
    ).all():

        raise ValueError("Unexpected bootstrap repetitions.")

    if not np.allclose(
        summary_df["Number_Of_Seeds"],
        EXPECTED_SEEDS,
    ):

        raise ValueError("Unexpected number of seeds in summary.")

    # Confirm that seed 42 reproduces Contribution 23.
    original_df = pd.read_csv(
        ORIGINAL_RESULTS_PATH
    )

    seed_42_df = results_df[
        results_df["Random_Seed"] == 42
    ]

    comparison = seed_42_df.merge(
        original_df,
        on=[
            "Intersectional_Group",
            "Applicant_Count",
            "Metric",
        ],
        suffixes=("_new", "_original"),
        validate="one_to_one",
    )

    if len(comparison) != expected_populations * len(METRICS):

        raise ValueError(
            "Seed 42 could not be fully compared with "
            "Contribution 23."
        )

    for column in [
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "CI_Width",
        "Bootstrap_Standard_Error",
    ]:

        if not np.allclose(
            comparison[f"{column}_new"],
            comparison[f"{column}_original"],
            atol=1e-8,
            rtol=0,
        ):

            raise ValueError(
                f"Seed 42 reproduction failed for {column}."
            )

    print(
        "\nSeed 42 reproduction check: PASSED"
    )

    print(
        "Original Contribution 23 confidence intervals "
        "were successfully reproduced."
    )


# ---------------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------------

def main():
    """Run validation-only bootstrap seed stability analysis."""

    print("=" * 70)

    print(
        "INTERSECTIONAL CALIBRATION BOOTSTRAP SEED STABILITY"
    )

    print("=" * 70)

    results = load_validation_data()

    print(
        f"\nValidation applicants loaded: {len(results):,}"
    )

    print(
        "Independent test predictions are not accessed."
    )

    print(
        f"Random seeds: {RANDOM_SEEDS}"
    )

    print(
        f"Bootstrap repetitions per seed: "
        f"{BOOTSTRAP_REPETITIONS}"
    )

    print(
        f"Confidence level: {CONFIDENCE_LEVEL:.0%}"
    )

    groups, audit_rows = create_eligible_groups(
        results
    )

    if not groups:

        raise ValueError(
            "No eligible intersectional groups found."
        )

    all_groups = [
        ("Overall", results),
        *groups,
    ]

    output_rows = []

    # Each seed gets its own independent RNG.
    # The RNG is shared sequentially across populations,
    # matching Contribution 23's original methodology.

    for random_seed in RANDOM_SEEDS:

        print("\n" + "-" * 70)

        print(
            f"BOOTSTRAP RANDOM SEED: {random_seed}"
        )

        print("-" * 70)

        random_generator = np.random.default_rng(
            random_seed
        )

        for group_name, group in all_groups:

            print(
                f"Processing {group_name}: "
                f"{len(group):,} applicants"
            )

            group_rows = bootstrap_group(
                group_name,
                group,
                random_generator,
                random_seed,
            )

            output_rows.extend(group_rows)

    results_df = pd.DataFrame(output_rows)

    summary_df = create_stability_summary(
        results_df
    )

    audit_df = pd.DataFrame(audit_rows)

    validate_seed_results(
        results_df,
        summary_df,
        audit_df,
        expected_groups=len(groups),
    )

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    summary_df.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    audit_df.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 70)

    print("BOOTSTRAP SEED STABILITY SUMMARY")

    print("=" * 70)

    print(
        f"\nEligible intersectional groups: {len(groups)}"
    )

    print(
        f"Total populations: {len(all_groups)}"
    )

    print(
        f"Random seeds: {EXPECTED_SEEDS}"
    )

    print(
        f"Detailed result rows: {len(results_df)}"
    )

    print(
        f"Summary result rows: {len(summary_df)}"
    )

    print(
        f"Excluded groups: "
        f"{int((~audit_df['Eligible_For_Bootstrap']).sum())}"
    )

    print(
        "\nOverall calibration gap stability:"
    )

    print(
        summary_df[
            (
                summary_df["Intersectional_Group"]
                == "Overall"
            )
            & (
                summary_df["Metric"]
                == "Calibration_Gap"
            )
        ][
            [
                "Point_Estimate",
                "Mean_CI_Lower",
                "Mean_CI_Upper",
                "Std_CI_Lower",
                "Std_CI_Upper",
                "Mean_CI_Width",
                "CI_Width_Range",
            ]
        ].to_string(index=False)
    )

    print("\nSaved reports:")

    print(f" - {OUTPUT_PATH}")

    print(f" - {SUMMARY_OUTPUT_PATH}")

    print(f" - {AUDIT_OUTPUT_PATH}")

    print(
        "\nValidation-only bootstrap seed stability "
        "analysis completed."
    )


if __name__ == "__main__":
    main()
