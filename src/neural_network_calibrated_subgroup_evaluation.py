
"""
Calibrated Neural Network Subgroup Evaluation
Home Credit Default Risk Prediction

Evaluates Original, Platt Scaling, and Isotonic Regression
probabilities across gender and age groups.

Uses validation predictions only.
The calibration-fit and evaluation subsets are kept separate.
The independent test set is never used.
"""

from pathlib import Path

import matplotlib.pyplot as plt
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
FIGURE_DIR = REPORT_DIR / "figures"

GENDER_OUTPUT = (
    REPORT_DIR
    / "neural_network_calibrated_gender_evaluation.csv"
)

AGE_OUTPUT = (
    REPORT_DIR
    / "neural_network_calibrated_age_evaluation.csv"
)

BIN_OUTPUT = (
    REPORT_DIR
    / "neural_network_calibrated_subgroup_bins.csv"
)

GENDER_PLOT = (
    FIGURE_DIR
    / "neural_network_calibrated_gender_comparison.png"
)

AGE_PLOT = (
    FIGURE_DIR
    / "neural_network_calibrated_age_comparison.png"
)

CALIBRATION_PLOT = (
    FIGURE_DIR
    / "neural_network_calibrated_subgroup_curves.png"
)

RANDOM_STATE = 42
TEST_SIZE = 0.50
N_BINS = 10
EPSILON = 1e-7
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


# ---------------------------------------------------------
# Load and validate predictions
# ---------------------------------------------------------

def load_predictions():

    print("Loading individual validation predictions...")

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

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
        raise ValueError("Prediction file is empty.")

    if predictions[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected in prediction data."
        )

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    predictions["Actual_Default"] = (
        predictions["Actual_Default"].astype(int)
    )

    predictions["Predicted_Probability"] = (
        predictions["Predicted_Probability"].astype(float)
    )

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    probabilities = predictions[
        "Predicted_Probability"
    ].to_numpy()

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Probabilities outside [0, 1].")

    print(f"Validation predictions: {len(predictions):,}")

    return predictions


# ---------------------------------------------------------
# Reproduce calibration fit/evaluation split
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

    fit_ids = set(fit_data["Applicant_ID"])

    evaluation_ids = set(
        evaluation_data["Applicant_ID"]
    )

    if fit_ids.intersection(evaluation_ids):
        raise ValueError(
            "Applicant overlap between calibration subsets."
        )

    print(f"Calibration-fit applicants: {len(fit_data):,}")
    print(
        "Calibration-evaluation applicants: "
        f"{len(evaluation_data):,}"
    )

    return fit_data, evaluation_data


# ---------------------------------------------------------
# Fit Platt and Isotonic calibration
# ---------------------------------------------------------

def fit_calibration_methods(fit_data, evaluation_data):

    print("\nFitting calibration methods...")

    fit_y = fit_data["Actual_Default"].to_numpy()

    fit_probabilities = fit_data[
        "Predicted_Probability"
    ].to_numpy()

    evaluation_probabilities = evaluation_data[
        "Predicted_Probability"
    ].to_numpy()

    clipped_fit = np.clip(
        fit_probabilities,
        EPSILON,
        1 - EPSILON,
    )

    clipped_evaluation = np.clip(
        evaluation_probabilities,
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

    platt_probabilities = platt_model.predict_proba(
        evaluation_logits
    )[:, 1]

    print("Platt Scaling fitted.")

    isotonic_model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    isotonic_model.fit(
        fit_probabilities,
        fit_y,
    )

    isotonic_probabilities = isotonic_model.predict(
        evaluation_probabilities
    )

    print("Isotonic Regression fitted.")

    evaluation_data = evaluation_data.copy()

    evaluation_data["Original_Probability"] = (
        evaluation_probabilities
    )

    evaluation_data["Platt_Scaling_Probability"] = (
        platt_probabilities
    )

    evaluation_data["Isotonic_Regression_Probability"] = (
        isotonic_probabilities
    )

    return evaluation_data


# ---------------------------------------------------------
# Merge demographic information
# ---------------------------------------------------------

def merge_demographics(evaluation_data):

    print("\nLoading applicant demographic information...")

    demographic_data = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    results = evaluation_data.merge(
        demographic_data,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
    )

    if len(results) != len(evaluation_data):
        raise ValueError(
            "Applicant count changed after demographic merge."
        )

    if results["CODE_GENDER"].isna().any():
        raise ValueError("Missing gender matches detected.")

    if results["DAYS_BIRTH"].isna().any():
        raise ValueError("Missing age matches detected.")

    if results["TARGET"].isna().any():
        raise ValueError("Missing target matches detected.")

    if not np.array_equal(
        results["Actual_Default"].to_numpy(),
        results["TARGET"].astype(int).to_numpy(),
    ):
        raise ValueError(
            "Actual target does not match raw dataset."
        )

    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    if not (results["Age_Years"] > 0).all():
        raise ValueError("Invalid age values detected.")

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
# Calculate subgroup ECE and calibration bins
# ---------------------------------------------------------

def calculate_calibration_bins(group_data, probability_column):

    frame = group_data[
        ["Actual_Default", probability_column]
    ].copy()

    frame = frame.rename(
        columns={
            probability_column: "Probability",
        }
    )

    # Equal-frequency bins, allowing duplicate edges.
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

    bins = grouped.agg(
        Applicant_Count=("Actual_Default", "size"),
        Mean_Predicted_Probability=("Probability", "mean"),
        Observed_Default_Rate=("Actual_Default", "mean"),
        Minimum_Probability=("Probability", "min"),
        Maximum_Probability=("Probability", "max"),
    ).reset_index()

    bins["Absolute_Calibration_Gap"] = (
        bins["Mean_Predicted_Probability"]
        - bins["Observed_Default_Rate"]
    ).abs()

    weights = bins["Applicant_Count"] / len(frame)

    ece = np.sum(
        weights * bins["Absolute_Calibration_Gap"]
    )

    bins["Bin"] = bins["Bin"] + 1

    return ece, bins


# ---------------------------------------------------------
# Evaluate demographic groups
# ---------------------------------------------------------

def evaluate_groups(
    results,
    group_column,
    group_labels,
    output_path,
    demographic_name,
):

    print(
        f"\nEvaluating calibrated probabilities by {demographic_name}..."
    )

    probability_methods = {
        "Original": "Original_Probability",
        "Platt_Scaling": "Platt_Scaling_Probability",
        "Isotonic_Regression": "Isotonic_Regression_Probability",
    }

    metric_rows = []
    bin_rows = []

    for group_label in group_labels:

        group_data = results[
            results[group_column] == group_label
        ].copy()

        if len(group_data) < MIN_GROUP_SIZE:

            print(
                f"Skipping {group_label}: "
                f"only {len(group_data)} applicants."
            )

            continue

        y_true = group_data[
            "Actual_Default"
        ].to_numpy()

        for method_name, probability_column in (
            probability_methods.items()
        ):

            probabilities = group_data[
                probability_column
            ].to_numpy()

            ece, bins = calculate_calibration_bins(
                group_data,
                probability_column,
            )

            brier = brier_score_loss(
                y_true,
                probabilities,
            )

            mean_probability = probabilities.mean()

            actual_rate = y_true.mean()

            gap = abs(
                mean_probability - actual_rate
            )

            metric_rows.append(
                {
                    "Demographic": demographic_name,
                    "Group": str(group_label),
                    "Method": method_name,
                    "Applicant_Count": len(group_data),
                    "Actual_Default_Count": int(y_true.sum()),
                    "Actual_Default_Rate": actual_rate,
                    "Mean_Predicted_Probability": mean_probability,
                    "Absolute_Overall_Calibration_Gap": gap,
                    "Brier_Score": brier,
                    "Expected_Calibration_Error": ece,
                }
            )

            bins.insert(
                0,
                "Method",
                method_name,
            )

            bins.insert(
                0,
                "Group",
                str(group_label),
            )

            bins.insert(
                0,
                "Demographic",
                demographic_name,
            )

            bin_rows.append(bins)

    if not metric_rows:
        raise ValueError(
            f"No eligible {demographic_name} groups found."
        )

    metrics = pd.DataFrame(metric_rows)

    bins_report = pd.concat(
        bin_rows,
        ignore_index=True,
    )

    metrics.to_csv(
        output_path,
        index=False,
        float_format="%.8f",
    )

    print(f"Saved subgroup report: {output_path}")

    return metrics, bins_report


# ---------------------------------------------------------
# Plot subgroup Brier Score comparison
# ---------------------------------------------------------

def generate_metric_plot(
    metrics,
    demographic_name,
    output_path,
):

    print(
        f"\nGenerating {demographic_name} Brier Score chart..."
    )

    pivot = metrics.pivot(
        index="Group",
        columns="Method",
        values="Brier_Score",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.8,
    )

    ax.set_title(
        f"{demographic_name} Subgroup Brier Score Comparison"
    )

    ax.set_xlabel(f"{demographic_name} Group")
    ax.set_ylabel("Brier Score (Lower is Better)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Calibration Method")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_path}")


# ---------------------------------------------------------
# Plot subgroup calibration curves
# ---------------------------------------------------------

def generate_calibration_curves(
    bins_report,
    demographic_name,
    output_path,
):

    print(
        f"\nGenerating {demographic_name} calibration curves..."
    )

    groups = bins_report["Group"].unique()

    fig, axes = plt.subplots(
        nrows=len(groups),
        ncols=1,
        figsize=(9, max(5, 4 * len(groups))),
        squeeze=False,
    )

    methods = [
        "Original",
        "Platt_Scaling",
        "Isotonic_Regression",
    ]

    for index, group in enumerate(groups):

        ax = axes[index, 0]

        for method in methods:

            subset = bins_report[
                (bins_report["Group"] == group)
                & (bins_report["Method"] == method)
            ]

            ax.plot(
                subset["Mean_Predicted_Probability"],
                subset["Observed_Default_Rate"],
                marker="o",
                linewidth=1.8,
                label=method.replace("_", " "),
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect Calibration",
        )

        ax.set_title(f"{demographic_name}: {group}")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Default Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_path}")


# ---------------------------------------------------------
# Display results
# ---------------------------------------------------------

def display_results(gender_metrics, age_metrics):

    print("\n" + "=" * 90)
    print("CALIBRATED GENDER SUBGROUP RESULTS")
    print("=" * 90)

    print(
        gender_metrics.round(5).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("CALIBRATED AGE SUBGROUP RESULTS")
    print("=" * 90)

    print(
        age_metrics.round(5).to_string(index=False)
    )

    print("\nInterpretation:")
    print("- Lower Brier Score indicates better probability accuracy.")
    print("- Lower ECE indicates smaller within-group calibration gaps.")
    print("- Lower overall calibration gap indicates closer group means.")
    print(
        "- Subgroup differences are descriptive and do not prove "
        "fairness or discrimination."
    )

    print(
        "\nThe evaluation subset was not used to fit the calibrators."
    )

    print("The independent test set remains untouched.")

    print("\n" + "=" * 90)
    print("CALIBRATED SUBGROUP EVALUATION COMPLETED")
    print("=" * 90)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    REPORT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)

    predictions = load_predictions()

    fit_data, evaluation_data = (
        split_validation_predictions(predictions)
    )

    calibrated_data = fit_calibration_methods(
        fit_data,
        evaluation_data,
    )

    results = merge_demographics(
        calibrated_data
    )

    gender_metrics, gender_bins = evaluate_groups(
        results=results,
        group_column="CODE_GENDER",
        group_labels=["F", "M"],
        output_path=GENDER_OUTPUT,
        demographic_name="Gender",
    )

    age_metrics, age_bins = evaluate_groups(
        results=results,
        group_column="Age_Group",
        group_labels=AGE_LABELS,
        output_path=AGE_OUTPUT,
        demographic_name="Age",
    )

    all_bins = pd.concat(
        [gender_bins, age_bins],
        ignore_index=True,
    )

    all_bins.to_csv(
        BIN_OUTPUT,
        index=False,
        float_format="%.8f",
    )

    print(f"\nSaved combined calibration bins: {BIN_OUTPUT}")

    generate_metric_plot(
        gender_metrics,
        "Gender",
        GENDER_PLOT,
    )

    generate_metric_plot(
        age_metrics,
        "Age",
        AGE_PLOT,
    )

    generate_calibration_curves(
        gender_bins,
        "Gender",
        FIGURE_DIR / "neural_network_calibrated_gender_curves.png",
    )

    generate_calibration_curves(
        age_bins,
        "Age",
        FIGURE_DIR / "neural_network_calibrated_age_curves.png",
    )

    display_results(
        gender_metrics,
        age_metrics,
    )


if __name__ == "__main__":
    main()
