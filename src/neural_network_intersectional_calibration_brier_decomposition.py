
"""Analyze intersectional Brier decomposition and logistic calibration."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

RAW_DATA_PATH = Path(
    "data/raw/application_train.csv"
)

DECOMPOSITION_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_brier_decomposition.csv"
)

BIN_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_brier_decomposition_bins.csv"
)

LOGISTIC_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_logistic_calibration.csv"
)

AUDIT_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_brier_logistic_audit.csv"
)

MIN_GROUP_SIZE = 100
MIN_CLASS_SUPPORT = 20
NUMBER_OF_BINS = 10
PROBABILITY_EPSILON = 1e-8
MAX_ITERATIONS = 200
IDENTITY_TOLERANCE = 1e-10

GENDER_ORDER = ["F", "M"]

AGE_GROUP_ORDER = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]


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
        "Predicted_Class",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing prediction columns: {missing_columns}"
        )

    if predictions.empty:
        raise ValueError("Validation predictions are empty.")

    if predictions["Applicant_ID"].isna().any():
        raise ValueError("Missing applicant IDs.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs.")

    for column in [
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    ]:
        predictions[column] = pd.to_numeric(
            predictions[column],
            errors="raise",
        )

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Actual labels must be binary.")

    if not predictions["Predicted_Class"].isin([0, 1]).all():
        raise ValueError("Predicted classes must be binary.")

    probabilities = predictions["Predicted_Probability"]

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predicted probabilities.")

    if not probabilities.between(0, 1).all():
        raise ValueError("Probabilities must be in [0, 1].")

    # Read demographic columns only.
    # TARGET is intentionally excluded.
    demographics = pd.read_csv(
        RAW_DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
        ],
    )

    demographics = demographics[
        demographics["SK_ID_CURR"].isin(
            predictions["Applicant_ID"]
        )
    ].copy()

    if demographics.empty:
        raise ValueError("No matching demographic records.")

    if demographics["SK_ID_CURR"].duplicated().any():
        raise ValueError("Duplicate demographic applicant IDs.")

    if demographics[
        ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH"]
    ].isna().any().any():
        raise ValueError("Missing demographic values.")

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not results["_merge"].eq("both").all():
        raise ValueError("Unmatched validation demographics.")

    results.drop(
        columns=["SK_ID_CURR", "_merge"],
        inplace=True,
    )

    if len(results) != len(predictions):
        raise ValueError("Applicant count changed after merge.")

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if (
        ~np.isfinite(results["Age_Years"])
    ).any() or (results["Age_Years"] <= 0).any():
        raise ValueError("Invalid applicant ages.")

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
        raise ValueError("Unassigned age groups.")

    results["CODE_GENDER"] = (
        results["CODE_GENDER"].astype(str)
    )

    return results


def create_intersectional_groups(results):
    """Create eligible gender-age groups and audit exclusions."""

    groups = []
    audit_rows = []

    for gender in ["F", "M", "XNA"]:
        gender_count = int(
            (results["CODE_GENDER"] == gender).sum()
        )

        audit_rows.append(
            {
                "Group_Type": "Gender",
                "Group": gender,
                "Applicant_Count": gender_count,
                "Actual_Default_Support": np.nan,
                "Actual_Non_Default_Support": np.nan,
                "Eligible_For_Analysis": np.nan,
                "Exclusion_Reason": "Descriptive count",
            }
        )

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

            count = len(group)
            defaults = int(group["Actual_Default"].sum())
            non_defaults = count - defaults

            eligible = (
                count >= MIN_GROUP_SIZE
                and defaults >= MIN_CLASS_SUPPORT
                and non_defaults >= MIN_CLASS_SUPPORT
            )

            if count < MIN_GROUP_SIZE:
                reason = "Below minimum group size"
            elif defaults < MIN_CLASS_SUPPORT:
                reason = "Insufficient default support"
            elif non_defaults < MIN_CLASS_SUPPORT:
                reason = "Insufficient non-default support"
            else:
                reason = "Eligible"

            audit_rows.append(
                {
                    "Group_Type": "Gender x Age",
                    "Group": group_name,
                    "Applicant_Count": count,
                    "Actual_Default_Support": defaults,
                    "Actual_Non_Default_Support": non_defaults,
                    "Eligible_For_Analysis": eligible,
                    "Exclusion_Reason": reason,
                }
            )

            if eligible:
                groups.append((group_name, group))

    return groups, audit_rows


def calculate_brier_decomposition(group, group_name):
    """Calculate 10-bin grouped empirical Brier decomposition.

    Brier_Score is calculated from continuous predictions.
    Grouped_Brier_Score is calculated from binned forecasts.

    The decomposition identity is checked against Grouped_Brier_Score,
    not the original continuous-prediction Brier score.
    """

    actual = group["Actual_Default"].to_numpy(dtype=int)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    applicant_count = len(actual)

    prevalence = float(np.mean(actual))

    brier_score = float(
        np.mean((probability - actual) ** 2)
    )

    uncertainty = prevalence * (1 - prevalence)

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

    bin_rows = []

    reliability = 0.0
    resolution = 0.0
    grouped_brier_score = 0.0

    for bin_index in range(NUMBER_OF_BINS):

        mask = bin_indices == bin_index

        bin_actual = actual[mask]
        bin_probability = probability[mask]

        count = len(bin_actual)

        if count == 0:
            mean_probability = np.nan
            observed_rate = np.nan
            bin_reliability = 0.0
            bin_resolution = 0.0
            bin_grouped_brier = 0.0

        else:
            mean_probability = float(
                np.mean(bin_probability)
            )

            observed_rate = float(
                np.mean(bin_actual)
            )

            weight = count / applicant_count

            bin_reliability = (
                weight
                * (mean_probability - observed_rate) ** 2
            )

            bin_resolution = (
                weight
                * (observed_rate - prevalence) ** 2
            )

            bin_grouped_brier = weight * (
                observed_rate * (1 - observed_rate)
                + (mean_probability - observed_rate) ** 2
            )

            reliability += bin_reliability
            resolution += bin_resolution
            grouped_brier_score += bin_grouped_brier

        bin_rows.append(
            {
                "Intersectional_Group": group_name,
                "Probability_Bin": (
                    f"{bin_edges[bin_index]:.1f}-"
                    f"{bin_edges[bin_index + 1]:.1f}"
                ),
                "Bin_Lower_Bound": bin_edges[bin_index],
                "Bin_Upper_Bound": bin_edges[bin_index + 1],
                "Applicant_Count": count,
                "Mean_Predicted_Probability": mean_probability,
                "Observed_Default_Rate": observed_rate,
                "Bin_Reliability": bin_reliability,
                "Bin_Resolution": bin_resolution,
                "Bin_Grouped_Brier_Contribution": (
                    bin_grouped_brier
                ),
            }
        )

    reconstructed_brier = (
        reliability - resolution + uncertainty
    )

    decomposition_difference = (
        grouped_brier_score - reconstructed_brier
    )

    metrics = {
        "Intersectional_Group": group_name,
        "Applicant_Count": applicant_count,
        "Actual_Default_Support": int(actual.sum()),
        "Actual_Non_Default_Support": int(
            applicant_count - actual.sum()
        ),
        "Observed_Default_Rate": prevalence,
        "Brier_Score": brier_score,
        "Grouped_Brier_Score": grouped_brier_score,
        "Raw_vs_Grouped_Brier_Difference": (
            brier_score - grouped_brier_score
        ),
        "Reliability": reliability,
        "Resolution": resolution,
        "Uncertainty": uncertainty,
        "Reconstructed_Brier_Score": reconstructed_brier,
        "Decomposition_Difference": decomposition_difference,
        "Absolute_Decomposition_Difference": abs(
            decomposition_difference
        ),
        "Non_Empty_Bins": int(
            sum(row["Applicant_Count"] > 0 for row in bin_rows)
        ),
        "Decomposition_Method": "10-bin grouped empirical",
    }

    return metrics, bin_rows


def calculate_logistic_calibration(group, group_name):
    """Estimate calibration intercept, slope and CITL."""

    actual = group["Actual_Default"].to_numpy(dtype=int)

    probability = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    clipped_probability = np.clip(
        probability,
        PROBABILITY_EPSILON,
        1 - PROBABILITY_EPSILON,
    )

    logit_probability = np.log(
        clipped_probability / (1 - clipped_probability)
    )

    result = {
        "Intersectional_Group": group_name,
        "Applicant_Count": len(actual),
        "Actual_Default_Support": int(actual.sum()),
        "Calibration_Intercept": np.nan,
        "Calibration_Slope": np.nan,
        "Calibration_In_The_Large": np.nan,
        "Model_Converged": False,
        "CITL_Converged": False,
        "Calibration_Status": "Not fitted",
        "CITL_Status": "Not fitted",
    }

    try:
        design_matrix = pd.DataFrame(
            {
                "const": np.ones(len(actual)),
                "logit_probability": logit_probability,
            }
        )

        model = sm.GLM(
            actual,
            design_matrix,
            family=sm.families.Binomial(),
        )

        fitted = model.fit(
            maxiter=MAX_ITERATIONS,
        )

        result["Calibration_Intercept"] = float(
            fitted.params["const"]
        )

        result["Calibration_Slope"] = float(
            fitted.params["logit_probability"]
        )

        result["Model_Converged"] = bool(
            fitted.converged
        )

        result["Calibration_Status"] = (
            "Converged"
            if fitted.converged
            else "Did not converge"
        )

    except Exception as error:
        result["Calibration_Status"] = (
            f"Failed: {type(error).__name__}: {error}"
        )

    try:
        citl_design = pd.DataFrame(
            {"const": np.ones(len(actual))}
        )

        citl_model = sm.GLM(
            actual,
            citl_design,
            family=sm.families.Binomial(),
            offset=logit_probability,
        )

        citl_fitted = citl_model.fit(
            maxiter=MAX_ITERATIONS,
        )

        result["Calibration_In_The_Large"] = float(
            citl_fitted.params["const"]
        )

        result["CITL_Converged"] = bool(
            citl_fitted.converged
        )

        result["CITL_Status"] = (
            "Converged"
            if citl_fitted.converged
            else "Did not converge"
        )

    except Exception as error:
        result["CITL_Status"] = (
            f"Failed: {type(error).__name__}: {error}"
        )

    return result


def main():
    """Run validation-only Brier and logistic calibration analysis."""

    print("=" * 75)
    print("INTERSECTIONAL BRIER DECOMPOSITION")
    print("AND LOGISTIC CALIBRATION ANALYSIS")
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

    intersectional_groups, eligibility_audit = (
        create_intersectional_groups(results)
    )

    analysis_groups = [
        ("Overall", results.copy())
    ]

    analysis_groups.extend(intersectional_groups)

    decomposition_rows = []
    bin_rows = []
    logistic_rows = []

    for group_name, group in analysis_groups:

        print(f"\nAnalyzing: {group_name}")

        decomposition, group_bins = (
            calculate_brier_decomposition(
                group,
                group_name,
            )
        )

        logistic = calculate_logistic_calibration(
            group,
            group_name,
        )

        decomposition_rows.append(decomposition)
        bin_rows.extend(group_bins)
        logistic_rows.append(logistic)

    decomposition_df = pd.DataFrame(
        decomposition_rows
    )

    bins_df = pd.DataFrame(
        bin_rows
    )

    logistic_df = pd.DataFrame(
        logistic_rows
    )

    # Numerical decomposition identity audit.
    identity_passed = (
        decomposition_df[
            "Absolute_Decomposition_Difference"
        ] <= IDENTITY_TOLERANCE
    )

    decomposition_df["Identity_Check_Passed"] = (
        identity_passed
    )

    # Check that bin counts reconstruct each group size.
    bin_count_totals = (
        bins_df.groupby("Intersectional_Group")[
            "Applicant_Count"
        ].sum()
    )

    bin_counts_passed = all(
        int(bin_count_totals.get(row["Intersectional_Group"], -1))
        == int(row["Applicant_Count"])
        for _, row in decomposition_df.iterrows()
    )

    # Check logistic model convergence separately.
    logistic_convergence = bool(
        logistic_df["Model_Converged"].all()
    )

    citl_convergence = bool(
        logistic_df["CITL_Converged"].all()
    )

    audit_rows = list(eligibility_audit)

    audit_rows.extend(
        [
            {
                "Group_Type": "Audit",
                "Group": "Validation predictions only",
                "Applicant_Count": len(results),
                "Eligible_For_Analysis": True,
                "Exclusion_Reason": (
                    "PASS: saved validation predictions were used."
                ),
            },
            {
                "Group_Type": "Audit",
                "Group": "Raw demographic columns only",
                "Applicant_Count": len(results),
                "Eligible_For_Analysis": True,
                "Exclusion_Reason": (
                    "PASS: only SK_ID_CURR, CODE_GENDER and "
                    "DAYS_BIRTH were read; TARGET was excluded."
                ),
            },
            {
                "Group_Type": "Audit",
                "Group": "Brier decomposition identity",
                "Applicant_Count": len(decomposition_df),
                "Eligible_For_Analysis": bool(
                    identity_passed.all()
                ),
                "Exclusion_Reason": (
                    "PASS: grouped Brier = Reliability - "
                    "Resolution + Uncertainty within tolerance."
                    if identity_passed.all()
                    else "FAIL: grouped Brier identity mismatch."
                ),
            },
            {
                "Group_Type": "Audit",
                "Group": "Bin count consistency",
                "Applicant_Count": len(bins_df),
                "Eligible_For_Analysis": bin_counts_passed,
                "Exclusion_Reason": (
                    "PASS: bin counts sum to each group size."
                    if bin_counts_passed
                    else "FAIL: bin counts do not match group sizes."
                ),
            },
            {
                "Group_Type": "Audit",
                "Group": "Logistic calibration convergence",
                "Applicant_Count": len(logistic_df),
                "Eligible_For_Analysis": logistic_convergence,
                "Exclusion_Reason": (
                    "PASS: all logistic models converged."
                    if logistic_convergence
                    else "WARNING: one or more logistic models "
                    "did not converge."
                ),
            },
            {
                "Group_Type": "Audit",
                "Group": "CITL convergence",
                "Applicant_Count": len(logistic_df),
                "Eligible_For_Analysis": citl_convergence,
                "Exclusion_Reason": (
                    "PASS: all CITL models converged."
                    if citl_convergence
                    else "WARNING: one or more CITL models "
                    "did not converge."
                ),
            },
        ]
    )

    audit_df = pd.DataFrame(audit_rows)

    # Save all outputs.
    DECOMPOSITION_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    decomposition_df.to_csv(
        DECOMPOSITION_OUTPUT_PATH,
        index=False,
    )

    bins_df.to_csv(
        BIN_OUTPUT_PATH,
        index=False,
    )

    logistic_df.to_csv(
        LOGISTIC_OUTPUT_PATH,
        index=False,
    )

    audit_df.to_csv(
        AUDIT_OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 75)
    print("BRIER DECOMPOSITION SUMMARY")
    print("=" * 75)

    print(
        decomposition_df[
            [
                "Intersectional_Group",
                "Applicant_Count",
                "Brier_Score",
                "Grouped_Brier_Score",
                "Reliability",
                "Resolution",
                "Uncertainty",
                "Absolute_Decomposition_Difference",
                "Identity_Check_Passed",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("LOGISTIC CALIBRATION SUMMARY")
    print("=" * 75)

    print(
        logistic_df[
            [
                "Intersectional_Group",
                "Calibration_Intercept",
                "Calibration_Slope",
                "Calibration_In_The_Large",
                "Model_Converged",
                "CITL_Converged",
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
    print(DECOMPOSITION_OUTPUT_PATH)
    print(BIN_OUTPUT_PATH)
    print(LOGISTIC_OUTPUT_PATH)
    print(AUDIT_OUTPUT_PATH)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
