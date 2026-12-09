
"""
Neural Network Calibration Bootstrap Confidence Intervals
Home Credit Default Risk Prediction

Calculates 95% percentile bootstrap confidence intervals
for Brier Score and Expected Calibration Error (ECE).

Evaluates Original, Platt Scaling, and Isotonic Regression
across gender and age groups.

Uses the existing validation calibration split.
The independent test set is never used.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "neural_network_individual_predictions.csv"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "application_train.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

OUTPUT_PATH = (
    REPORT_DIR
    / "neural_network_calibration_bootstrap_ci.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.50
EPSILON = 1e-7

N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.95
N_BINS = 10

MIN_GROUP_SIZE = 100

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

PROBABILITY_METHODS = {
    "Original": "Original_Probability",
    "Platt_Scaling": "Platt_Scaling_Probability",
    "Isotonic_Regression": "Isotonic_Regression_Probability",
}


# ---------------------------------------------------------
# Load validation predictions
# ---------------------------------------------------------

def load_predictions():

    print("Loading individual validation predictions...")

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing = [
        column
        for column in required
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if predictions.empty:
        raise ValueError("Prediction dataset is empty.")

    if predictions[required].isnull().any().any():
        raise ValueError("Missing values detected.")

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    predictions["Actual_Default"] = (
        predictions["Actual_Default"].astype(int)
    )

    probabilities = predictions[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if not np.all(
        (probabilities >= 0) & (probabilities <= 1)
    ):
        raise ValueError("Probabilities outside [0, 1].")

    print(f"Validation predictions: {len(predictions):,}")

    return predictions


# ---------------------------------------------------------
# Reproduce calibration split
# ---------------------------------------------------------

def split_validation_predictions(predictions):

    print("\nReproducing calibration split...")

    indices = np.arange(len(predictions))

    y = predictions["Actual_Default"].to_numpy()

    fit_indices, evaluation_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    fit_data = predictions.iloc[fit_indices].copy()

    evaluation_data = predictions.iloc[
        evaluation_indices
    ].copy()

    if set(fit_data["Applicant_ID"]).intersection(
        set(evaluation_data["Applicant_ID"])
    ):
        raise ValueError("Calibration split overlap detected.")

    print(f"Calibration-fit applicants: {len(fit_data):,}")
    print(
        "Calibration-evaluation applicants: "
        f"{len(evaluation_data):,}"
    )

    return fit_data, evaluation_data


# ---------------------------------------------------------
# Fit calibration methods
# ---------------------------------------------------------

def fit_calibration_methods(fit_data, evaluation_data):

    print("\nFitting calibration methods...")

    fit_y = fit_data["Actual_Default"].to_numpy()

    fit_prob = fit_data[
        "Predicted_Probability"
    ].to_numpy()

    evaluation_prob = evaluation_data[
        "Predicted_Probability"
    ].to_numpy()

    clipped_fit = np.clip(
        fit_prob,
        EPSILON,
        1 - EPSILON,
    )

    clipped_evaluation = np.clip(
        evaluation_prob,
        EPSILON,
        1 - EPSILON,
    )

    fit_logits = np.log(
        clipped_fit / (1 - clipped_fit)
    ).reshape(-1, 1)

    evaluation_logits = np.log(
        clipped_evaluation / (1 - clipped_evaluation)
    ).reshape(-1, 1)

    platt_model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    platt_model.fit(
        fit_logits,
        fit_y,
    )

    platt_probabilities = (
        platt_model.predict_proba(
            evaluation_logits
        )[:, 1]
    )

    isotonic_model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    isotonic_model.fit(
        fit_prob,
        fit_y,
    )

    isotonic_probabilities = isotonic_model.predict(
        evaluation_prob
    )

    results = evaluation_data.copy()

    results["Original_Probability"] = evaluation_prob

    results["Platt_Scaling_Probability"] = (
        platt_probabilities
    )

    results["Isotonic_Regression_Probability"] = (
        isotonic_probabilities
    )

    print("Platt Scaling fitted.")
    print("Isotonic Regression fitted.")

    return results


# ---------------------------------------------------------
# Merge demographic information
# ---------------------------------------------------------

def merge_demographics(results):

    print("\nLoading demographic information...")

    demographics = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    results = results.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
    )

    if len(results) == 0:
        raise ValueError("No demographic records matched.")

    if results[
        ["CODE_GENDER", "DAYS_BIRTH", "TARGET"]
    ].isnull().any().any():
        raise ValueError("Missing demographic matches.")

    if not np.array_equal(
        results["Actual_Default"].to_numpy(),
        results["TARGET"].astype(int).to_numpy(),
    ):
        raise ValueError("Target mismatch detected.")

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if results["Age_Group"].isna().any():
        raise ValueError("Unassigned age groups detected.")

    print("Demographic matching successful.")

    return results


# ---------------------------------------------------------
# Calculate ECE
# ---------------------------------------------------------

def calculate_ece(y_true, probabilities):

    frame = pd.DataFrame({
        "Actual": y_true,
        "Probability": probabilities,
    })

    if len(frame) < 2:
        return np.nan

    frame["Bin"] = pd.qcut(
        frame["Probability"],
        q=min(N_BINS, len(frame)),
        labels=False,
        duplicates="drop",
    )

    grouped = frame.groupby(
        "Bin",
        observed=True,
    )

    bin_metrics = grouped.agg(
        Count=("Actual", "size"),
        Mean_Probability=("Probability", "mean"),
        Observed_Rate=("Actual", "mean"),
    )

    gaps = (
        bin_metrics["Mean_Probability"]
        - bin_metrics["Observed_Rate"]
    ).abs()

    weights = bin_metrics["Count"] / len(frame)

    return float(np.sum(weights * gaps))


# ---------------------------------------------------------
# Calculate Brier Score and ECE
# ---------------------------------------------------------

def calculate_metrics(y_true, probabilities):

    brier = brier_score_loss(
        y_true,
        probabilities,
    )

    ece = calculate_ece(
        y_true,
        probabilities,
    )

    return float(brier), float(ece)


# ---------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------

def bootstrap_confidence_intervals(
    group_data,
    probability_column,
    rng,
):

    y_true = group_data[
        "Actual_Default"
    ].to_numpy()

    probabilities = group_data[
        probability_column
    ].to_numpy()

    sample_size = len(group_data)

    if sample_size < MIN_GROUP_SIZE:
        raise ValueError(
            "Group is too small for bootstrap evaluation."
        )

    # Original point estimates
    original_brier, original_ece = calculate_metrics(
        y_true,
        probabilities,
    )

    bootstrap_brier = np.empty(N_BOOTSTRAP)
    bootstrap_ece = np.empty(N_BOOTSTRAP)

    for iteration in range(N_BOOTSTRAP):

        sample_indices = rng.integers(
            0,
            sample_size,
            size=sample_size,
        )

        sampled_y = y_true[sample_indices]

        sampled_probabilities = (
            probabilities[sample_indices]
        )

        bootstrap_brier[iteration] = (
            brier_score_loss(
                sampled_y,
                sampled_probabilities,
            )
        )

        bootstrap_ece[iteration] = calculate_ece(
            sampled_y,
            sampled_probabilities,
        )

    alpha = 1 - CONFIDENCE_LEVEL

    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    brier_lower, brier_upper = np.percentile(
        bootstrap_brier,
        [lower_percentile, upper_percentile],
    )

    ece_lower, ece_upper = np.percentile(
        bootstrap_ece,
        [lower_percentile, upper_percentile],
    )

    return {
        "Brier_Score": original_brier,
        "Brier_CI_Lower": float(brier_lower),
        "Brier_CI_Upper": float(brier_upper),
        "ECE": original_ece,
        "ECE_CI_Lower": float(ece_lower),
        "ECE_CI_Upper": float(ece_upper),
    }


# ---------------------------------------------------------
# Evaluate all demographic groups
# ---------------------------------------------------------

def evaluate_demographic_groups(
    results,
    demographic_name,
    group_column,
    group_labels,
    rng,
):

    print(
        f"\nBootstrap evaluation: {demographic_name}"
    )

    rows = []

    for group_label in group_labels:

        group_data = results[
            results[group_column] == group_label
        ].copy()

        if len(group_data) < MIN_GROUP_SIZE:

            print(
                f"Skipping {group_label}: "
                f"{len(group_data)} applicants."
            )

            continue

        print(
            f"\nGroup: {group_label} "
            f"({len(group_data):,} applicants)"
        )

        y_true = group_data[
            "Actual_Default"
        ].to_numpy()

        for method_name, probability_column in (
            PROBABILITY_METHODS.items()
        ):

            print(
                f"  {method_name}: "
                f"running {N_BOOTSTRAP:,} bootstrap samples..."
            )

            metrics = bootstrap_confidence_intervals(
                group_data,
                probability_column,
                rng,
            )

            rows.append({
                "Demographic": demographic_name,
                "Group": str(group_label),
                "Method": method_name,
                "Applicant_Count": len(group_data),
                "Default_Count": int(y_true.sum()),
                "Actual_Default_Rate": float(y_true.mean()),
                **metrics,
                "Bootstrap_Iterations": N_BOOTSTRAP,
                "Confidence_Level": CONFIDENCE_LEVEL,
            })

    if not rows:
        raise ValueError(
            f"No eligible groups for {demographic_name}."
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 90)
    print("NEURAL NETWORK CALIBRATION BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 90)

    predictions = load_predictions()

    fit_data, evaluation_data = (
        split_validation_predictions(predictions)
    )

    calibrated_results = fit_calibration_methods(
        fit_data,
        evaluation_data,
    )

    results = merge_demographics(
        calibrated_results
    )

    rng = np.random.default_rng(RANDOM_STATE)

    gender_metrics = evaluate_demographic_groups(
        results=results,
        demographic_name="Gender",
        group_column="CODE_GENDER",
        group_labels=["F", "M"],
        rng=rng,
    )

    age_metrics = evaluate_demographic_groups(
        results=results,
        demographic_name="Age",
        group_column="Age_Group",
        group_labels=AGE_LABELS,
        rng=rng,
    )

    combined = pd.concat(
        [gender_metrics, age_metrics],
        ignore_index=True,
    )

    combined.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    print(
        f"\nSaved bootstrap report: {OUTPUT_PATH}"
    )

    print("\n" + "=" * 110)
    print("BOOTSTRAP CONFIDENCE INTERVAL RESULTS")
    print("=" * 110)

    display_columns = [
        "Demographic",
        "Group",
        "Method",
        "Applicant_Count",
        "Brier_Score",
        "Brier_CI_Lower",
        "Brier_CI_Upper",
        "ECE",
        "ECE_CI_Lower",
        "ECE_CI_Upper",
    ]

    print(
        combined[display_columns]
        .round(5)
        .to_string(index=False)
    )

    print("\nInterpretation:")
    print("- Lower Brier Score indicates better probability accuracy.")
    print("- Lower ECE indicates smaller calibration gaps.")
    print("- Confidence intervals describe bootstrap sampling uncertainty.")
    print("- Overlapping intervals do not establish statistical equivalence.")
    print("- This analysis does not prove fairness or discrimination.")
    print("- Calibration evaluation uses the validation evaluation subset.")
    print("- The independent test set remains untouched.")
    print("- Calibrators are fitted only on the calibration-fit subset.")

    print("\n" + "=" * 90)
    print("BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
