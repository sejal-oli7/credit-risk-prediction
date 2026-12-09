
"""
Neural Network Age Group Evaluation
Home Credit Default Risk Prediction

Evaluates the selected neural network across age groups
using validation-set predictions only.

The independent test set is not used.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


PREDICTIONS_PATH = (
    "reports/neural_network_individual_predictions.csv"
)

DATA_PATH = "data/raw/application_train.csv"

OUTPUT_PATH = (
    "reports/neural_network_age_group_evaluation.csv"
)

SELECTED_THRESHOLD = 0.654183

MIN_GROUP_SIZE = 100

AGE_BINS = [
    0,
    25,
    35,
    45,
    55,
    65,
    np.inf
]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+"
]


def evaluate_group(group_name, group_data):

    y_true = group_data["Actual_Default"]

    y_pred = group_data["Predicted_Class"]

    y_prob = group_data["Predicted_Probability"]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (tn + fp) > 0
        else 0
    )

    # Ranking metrics require both actual classes.
    if y_true.nunique() == 2:

        roc_auc = roc_auc_score(
            y_true,
            y_prob
        )

        average_precision = average_precision_score(
            y_true,
            y_prob
        )

    else:

        roc_auc = np.nan
        average_precision = np.nan

    return {

        "Age_Group": group_name,

        "Applicant_Count": len(group_data),

        "Mean_Age": group_data["Age_Years"].mean(),

        "Actual_Default_Count": int(y_true.sum()),

        "Actual_Default_Rate": y_true.mean(),

        "Predicted_Default_Count": int(y_pred.sum()),

        "Predicted_Default_Rate": y_pred.mean(),

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1_Score": f1,

        "Specificity": specificity,

        "False_Positive_Rate": false_positive_rate,

        "ROC_AUC": roc_auc,

        "Average_Precision": average_precision,

        "True_Negatives": int(tn),

        "False_Positives": int(fp),

        "False_Negatives": int(fn),

        "True_Positives": int(tp)
    }


def main():

    print("=" * 75)
    print("NEURAL NETWORK AGE GROUP EVALUATION")
    print("=" * 75)

    print("\nLoading individual validation predictions...")

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    print("Prediction records:", len(predictions))

    print("\nLoading applicant age information...")

    age_data = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "DAYS_BIRTH",
            "TARGET"
        ]
    )

    # Match applicants using their unique IDs.
    results = predictions.merge(
        age_data,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one"
    )

    # Validate matching and target alignment.
    assert len(results) == len(predictions)

    assert results["DAYS_BIRTH"].notna().all(), (
        "Some applicant ages could not be matched."
    )

    assert results["TARGET"].notna().all(), (
        "Some applicant targets could not be matched."
    )

    assert (
        results["Actual_Default"].to_numpy()
        == results["TARGET"].to_numpy()
    ).all(), "Actual target values do not match!"

    # DAYS_BIRTH contains negative day values.
    results["Age_Years"] = (
        -results["DAYS_BIRTH"] / 365.25
    )

    assert (
        results["Age_Years"] > 0
    ).all(), "Invalid applicant age detected."

    # Create descriptive age groups.
    results["Age_Group"] = pd.cut(
        results["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False
    )

    assert results["Age_Group"].notna().all(), (
        "Some applicants were not assigned an age group."
    )

    print("\nValidation age-group distribution:")

    print(
        results["Age_Group"]
        .value_counts()
        .reindex(AGE_LABELS)
    )

    print("\nEvaluating age groups...")

    evaluation_rows = []

    for age_group in AGE_LABELS:

        group_data = results[
            results["Age_Group"] == age_group
        ].copy()

        if len(group_data) < MIN_GROUP_SIZE:

            print(
                f"Skipping {age_group}: "
                "insufficient group size."
            )

            continue

        group_metrics = evaluate_group(
            age_group,
            group_data
        )

        evaluation_rows.append(
            group_metrics
        )

    if not evaluation_rows:

        raise ValueError(
            "No age groups met the minimum sample size."
        )

    evaluation = pd.DataFrame(
        evaluation_rows
    )

    evaluation.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== AGE GROUP RESULTS ==========")

    print(
        evaluation.round(4).to_string(index=False)
    )

    print("\n========== AGE GROUP METRIC RANGES ==========")

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "Specificity",
        "False_Positive_Rate",
        "ROC_AUC",
        "Average_Precision"
    ]

    for metric in metrics:

        minimum = evaluation[metric].min()

        maximum = evaluation[metric].max()

        difference = maximum - minimum

        print(
            f"{metric}: "
            f"Minimum={minimum:.4f}, "
            f"Maximum={maximum:.4f}, "
            f"Range={difference:.4f}"
        )

    print("\nSelected threshold:", SELECTED_THRESHOLD)

    print("\nMinimum group size:", MIN_GROUP_SIZE)

    print("\nOutput saved:", OUTPUT_PATH)

    print("\nAge group evaluation completed!")


if __name__ == "__main__":

    main()
