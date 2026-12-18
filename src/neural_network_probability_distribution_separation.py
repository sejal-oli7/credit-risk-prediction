"""
Prediction Probability Distribution Separation Analysis.

Compares predicted probability distributions between actual
non-default and default applicants.

Uses validation predictions only.
The independent test set is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

DATASET_PATH = Path(
    "data/raw/application_train.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_probability_distribution_separation.csv"
)

AUDIT_PATH = Path(
    "reports/neural_network_probability_distribution_separation_audit.csv"
)

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

OVERLAP_BINS = 100

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

GENDER_ORDER = ["F", "M"]

AGE_GROUP_ORDER = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]


# ============================================================
# AUDIT TRACKING
# ============================================================

AUDIT_RECORDS = []


def add_audit(check, status, details):
    AUDIT_RECORDS.append({
        "Audit_Check": check,
        "Status": status,
        "Details": details,
    })


def require(condition, message):
    if not condition:
        raise ValueError(message)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\nLoading validation predictions...")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_prediction_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
        "Predicted_Class",
    ]

    missing = [
        column
        for column in required_prediction_columns
        if column not in predictions.columns
    ]

    require(
        not missing,
        f"Missing prediction columns: {missing}",
    )

    require(
        not predictions.empty,
        "Prediction dataset is empty.",
    )

    require(
        not predictions["Applicant_ID"].duplicated().any(),
        "Duplicate applicant IDs in predictions.",
    )

    predictions["Actual_Default"] = pd.to_numeric(
        predictions["Actual_Default"],
        errors="raise",
    )

    predictions["Predicted_Probability"] = pd.to_numeric(
        predictions["Predicted_Probability"],
        errors="raise",
    )

    predictions["Predicted_Class"] = pd.to_numeric(
        predictions["Predicted_Class"],
        errors="raise",
    )

    require(
        predictions[required_prediction_columns].notna().all().all(),
        "Missing values in prediction columns.",
    )

    require(
        set(predictions["Actual_Default"].unique()).issubset({0, 1}),
        "Actual_Default must contain only 0 and 1.",
    )

    require(
        set(predictions["Predicted_Class"].unique()).issubset({0, 1}),
        "Predicted_Class must contain only 0 and 1.",
    )

    probabilities = predictions["Predicted_Probability"]

    require(
        np.isfinite(probabilities).all(),
        "Non-finite predicted probabilities detected.",
    )

    require(
        probabilities.between(0, 1).all(),
        "Predicted probabilities must be between 0 and 1.",
    )

    predictions["Actual_Default"] = (
        predictions["Actual_Default"].astype(int)
    )

    predictions["Predicted_Class"] = (
        predictions["Predicted_Class"].astype(int)
    )

    add_audit(
        "Prediction input validation",
        "PASS",
        f"{len(predictions)} validation predictions loaded.",
    )

    print("Loading matching demographic information...")

    demographics = pd.read_csv(
        DATASET_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
        ],
    )

    require(
        not demographics["SK_ID_CURR"].duplicated().any(),
        "Duplicate IDs in demographic data.",
    )

    require(
        demographics[
            ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH"]
        ].notna().all().all(),
        "Missing demographic values.",
    )

    require(
        set(demographics["CODE_GENDER"].unique()).issubset(
            {"F", "M", "XNA"}
        ),
        "Unexpected gender category.",
    )

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int(
        (results["_merge"] != "both").sum()
    )

    require(
        unmatched == 0,
        f"{unmatched} applicants could not be matched.",
    )

    results.drop(
        columns=["_merge", "SK_ID_CURR"],
        inplace=True,
    )

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    require(
        (results["Age_Years"] > 0).all(),
        "Invalid applicant ages detected.",
    )

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    require(
        results["Age_Group"].notna().all(),
        "Some applicants could not be assigned an age group.",
    )

    results["Intersectional_Group"] = (
        results["CODE_GENDER"].astype(str)
        + "_"
        + results["Age_Group"].astype(str)
    )

    add_audit(
        "Applicant demographic matching",
        "PASS",
        f"All {len(results)} applicants matched successfully.",
    )

    add_audit(
        "Raw target access",
        "PASS",
        "Only SK_ID_CURR, CODE_GENDER and DAYS_BIRTH were loaded.",
    )

    print("Validation applicants:", len(results))
    print("Demographic matching passed.")

    return results


# ============================================================
# DISTRIBUTION METRICS
# ============================================================

def calculate_overlap(probabilities_0, probabilities_1):
    """
    Estimate distribution overlap using fixed-width histograms.

    OVL = sum(min(density_0, density_1) * bin_width)

    The value ranges from 0 to 1.
    """

    bins = np.linspace(
        0,
        1,
        OVERLAP_BINS + 1,
    )

    density_0, _ = np.histogram(
        probabilities_0,
        bins=bins,
        density=True,
    )

    density_1, _ = np.histogram(
        probabilities_1,
        bins=bins,
        density=True,
    )

    bin_width = bins[1] - bins[0]

    overlap = np.sum(
        np.minimum(density_0, density_1)
        * bin_width
    )

    return float(np.clip(overlap, 0, 1))


def calculate_class_statistics(values, prefix):

    values = np.asarray(
        values,
        dtype=float,
    )

    return {
        f"{prefix}_Mean": float(np.mean(values)),
        f"{prefix}_Median": float(np.median(values)),
        f"{prefix}_Std": float(np.std(values, ddof=1)),
        f"{prefix}_Q25": float(np.quantile(values, 0.25)),
        f"{prefix}_Q75": float(np.quantile(values, 0.75)),
    }


def calculate_separation(group_name, group_data):

    probabilities_0 = (
        group_data.loc[
            group_data["Actual_Default"] == 0,
            "Predicted_Probability",
        ].to_numpy(dtype=float)
    )

    probabilities_1 = (
        group_data.loc[
            group_data["Actual_Default"] == 1,
            "Predicted_Probability",
        ].to_numpy(dtype=float)
    )

    count_0 = len(probabilities_0)
    count_1 = len(probabilities_1)

    require(
        count_0 >= MIN_CLASS_COUNT
        and count_1 >= MIN_CLASS_COUNT,
        f"Insufficient class support for {group_name}.",
    )

    # Distribution comparison.
    ks_result = ks_2samp(
        probabilities_0,
        probabilities_1,
        alternative="two-sided",
        method="auto",
    )

    wasserstein = wasserstein_distance(
        probabilities_0,
        probabilities_1,
    )

    overlap = calculate_overlap(
        probabilities_0,
        probabilities_1,
    )

    record = {
        "Group": group_name,
        "Total_Applicants": count_0 + count_1,
        "Non_Default_Count": count_0,
        "Default_Count": count_1,
        "Observed_Default_Rate": (
            count_1 / (count_0 + count_1)
        ),
        "KS_Statistic": float(ks_result.statistic),
        "KS_P_Value": float(ks_result.pvalue),
        "Wasserstein_Distance": float(wasserstein),
        "Overlap_Coefficient": overlap,
        "Distribution_Separation": 1 - overlap,
    }

    record.update(
        calculate_class_statistics(
            probabilities_0,
            "Non_Default",
        )
    )

    record.update(
        calculate_class_statistics(
            probabilities_1,
            "Default",
        )
    )

    return record


# ============================================================
# OVERALL AND INTERSECTIONAL ANALYSIS
# ============================================================

def run_analysis(results):

    records = []

    print("\nCalculating overall distribution separation...")

    overall = calculate_separation(
        "Overall",
        results,
    )

    records.append(overall)

    add_audit(
        "Overall class support",
        "PASS",
        (
            f"Non-default={overall['Non_Default_Count']}; "
            f"Default={overall['Default_Count']}."
        ),
    )

    print("\nCalculating Gender x Age separation...")

    eligible_groups = []

    for gender in GENDER_ORDER:
        for age_group in AGE_GROUP_ORDER:

            group_name = f"{gender}_{age_group}"

            group_data = results[
                results["Intersectional_Group"] == group_name
            ]

            total = len(group_data)

            count_0 = int(
                (group_data["Actual_Default"] == 0).sum()
            )

            count_1 = int(
                (group_data["Actual_Default"] == 1).sum()
            )

            if (
                total < MIN_GROUP_SIZE
                or count_0 < MIN_CLASS_COUNT
                or count_1 < MIN_CLASS_COUNT
            ):
                print(
                    f"Excluded {group_name}: "
                    f"n={total}, class0={count_0}, class1={count_1}"
                )
                continue

            eligible_groups.append(group_name)

            record = calculate_separation(
                group_name,
                group_data,
            )

            records.append(record)

            print(
                f"Completed {group_name}: "
                f"n={total}, KS={record['KS_Statistic']:.4f}, "
                f"OVL={record['Overlap_Coefficient']:.4f}"
            )

    add_audit(
        "Intersectional group eligibility",
        "PASS",
        (
            f"{len(eligible_groups)} eligible groups; "
            f"{len(eligible_groups) + 1} total analysis records "
            "(including Overall)."
        ),
    )

    output = pd.DataFrame(records)

    require(
        output["Group"].is_unique,
        "Duplicate group records detected.",
    )

    require(
        np.isfinite(
            output[
                [
                    "KS_Statistic",
                    "KS_P_Value",
                    "Wasserstein_Distance",
                    "Overlap_Coefficient",
                ]
            ].to_numpy()
        ).all(),
        "Non-finite separation metrics detected.",
    )

    require(
        output["Overlap_Coefficient"].between(0, 1).all(),
        "Overlap coefficient outside [0, 1].",
    )

    require(
        output["KS_Statistic"].between(0, 1).all(),
        "KS statistic outside [0, 1].",
    )

    return output


# ============================================================
# SAVE RESULTS AND AUDIT
# ============================================================

def save_outputs(output):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    add_audit(
        "Output file",
        "PASS",
        f"Saved {len(output)} records to {OUTPUT_PATH}.",
    )

    audit = pd.DataFrame(AUDIT_RECORDS)

    audit.to_csv(
        AUDIT_PATH,
        index=False,
    )

    print("\nResults saved:")
    print(OUTPUT_PATH)

    print("\nAudit saved:")
    print(AUDIT_PATH)

    print("\nAudit summary:")
    print(audit.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PREDICTION PROBABILITY DISTRIBUTION SEPARATION ANALYSIS")
    print("=" * 75)

    results = load_data()

    output = run_analysis(results)

    save_outputs(output)

    print("\nOVERALL DISTRIBUTION SEPARATION")
    print("=" * 75)

    print(
        output.loc[
            output["Group"] == "Overall"
        ].T.to_string(header=False)
    )

    print("\nANALYSIS COMPLETED.")
    print("Validation predictions only.")
    print("Independent test set was not accessed.")


if __name__ == "__main__":
    main()
