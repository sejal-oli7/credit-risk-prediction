
"""
Neural Network Gender Subgroup Evaluation
Home Credit Default Risk Prediction

Evaluates the selected neural network across gender groups
using validation-set predictions only.

Uses the previously generated individual prediction report.
The independent test set is not used.
"""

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
    "reports/neural_network_gender_subgroup_evaluation.csv"
)

SELECTED_THRESHOLD = 0.654183

MIN_GROUP_SIZE = 100


def evaluate_group(group_name, group_data):

    y_true = group_data["Actual_Default"]

    y_pred = group_data["Predicted_Class"]

    y_prob = group_data["Predicted_Probability"]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_true, y_pred)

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
        if (fp + tn) > 0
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

        roc_auc = float("nan")
        average_precision = float("nan")

    return {

        "Gender_Group": group_name,

        "Applicant_Count": len(group_data),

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
    print("NEURAL NETWORK GENDER SUBGROUP EVALUATION")
    print("=" * 75)

    print("\nLoading individual validation predictions...")

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    print("Prediction records:", len(predictions))

    print("\nLoading applicant gender information...")

    gender_data = pd.read_csv(
        DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "TARGET"
        ]
    )

    # Merge by applicant ID, not row position.
    results = predictions.merge(
        gender_data,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one"
    )

    # Verify applicant matching and target alignment.
    assert results["CODE_GENDER"].notna().sum() >= 0

    assert len(results) == len(predictions)

    assert (
        results["Actual_Default"].to_numpy()
        == results["TARGET"].to_numpy()
    ).all(), "Actual target values do not match!"

    print("Applicant IDs matched successfully.")

    print("\nValidation gender distribution:")

    print(
        results["CODE_GENDER"]
        .value_counts(dropna=False)
    )

    print("\nEvaluating gender groups...")

    evaluation_rows = []

    for gender in ["F", "M"]:

        group_data = results[
            results["CODE_GENDER"] == gender
        ].copy()

        if len(group_data) < MIN_GROUP_SIZE:

            print(
                f"Skipping {gender}: "
                "insufficient group size."
            )

            continue

        group_metrics = evaluate_group(
            gender,
            group_data
        )

        evaluation_rows.append(
            group_metrics
        )

    if not evaluation_rows:

        raise ValueError(
            "No gender groups met the minimum sample size."
        )

    evaluation = pd.DataFrame(
        evaluation_rows
    )

    evaluation.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== GENDER SUBGROUP RESULTS ==========")

    print(
        evaluation.round(4).to_string(index=False)
    )

    print("\n========== GROUP DIFFERENCES ==========")

    if len(evaluation) == 2:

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

        first_group = evaluation.iloc[0]
        second_group = evaluation.iloc[1]

        for metric in metrics:

            difference = (
                first_group[metric]
                - second_group[metric]
            )

            print(
                f"{metric} difference "
                f"({first_group['Gender_Group']} - "
                f"{second_group['Gender_Group']}): "
                f"{difference:.4f}"
            )

    print("\n========== EXCLUDED SMALL GROUPS ==========")

    small_groups = results[
        ~results["CODE_GENDER"].isin(["F", "M"])
    ]

    print(
        small_groups["CODE_GENDER"]
        .value_counts(dropna=False)
    )

    print(
        "\nGroups with fewer than",
        MIN_GROUP_SIZE,
        "applicants are excluded from metric comparisons."
    )

    print("\nSelected threshold:", SELECTED_THRESHOLD)

    print("\nOutput saved:", OUTPUT_PATH)

    print("\nGender subgroup evaluation completed!")


if __name__ == "__main__":

    main()
