"""
Intersectional Model Seed Stability Experiment
Home Credit Default Risk Prediction

Retrains the selected L2-regularized neural network using
multiple random seeds and compares validation performance
and Gender x Age fairness.

Only training and validation records are used.
The independent test set is not created, transformed,
predicted on, or evaluated.
"""

from pathlib import Path
import gc

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from src.feature_engineering import create_features
from src.neural_network_preprocessing import (
    create_neural_network_preprocessor,
)
from src.neural_network_regularization import (
    build_regularized_model,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/raw/application_train.csv")
OUTPUT_DIR = Path("reports")

SEEDS = [42, 21, 100, 2026, 7]

SELECTED_THRESHOLD = 0.654183

L2_STRENGTH = 0.001
DROPOUT_RATE = 0.0

EPOCHS = 20
BATCH_SIZE = 512
PATIENCE = 3
LEARNING_RATE = 0.001

MIN_GROUP_SIZE = 100
MIN_CLASS_COUNT = 20

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

GENDER_LABELS = ["F", "M"]


PERFORMANCE_PATH = (
    OUTPUT_DIR
    / "neural_network_intersectional_seed_performance.csv"
)

GROUP_METRICS_PATH = (
    OUTPUT_DIR
    / "neural_network_intersectional_seed_group_metrics.csv"
)

FAIRNESS_PATH = (
    OUTPUT_DIR
    / "neural_network_intersectional_seed_fairness.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "neural_network_intersectional_seed_stability_summary.csv"
)


# ============================================================
# TRAINING AND VALIDATION DATA
# ============================================================

def prepare_training_validation_data():
    """
    Reproduce the existing 64/16/20 split using indices.

    The independent test indices are discarded immediately.
    No test feature matrix is created or accessed.
    """

    print("\nLoading original dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Original shape:", df.shape)

    print("\nApplying row-wise feature engineering...")

    df = create_features(df)

    y = df["TARGET"]

    indices = np.arange(len(df))

    print("\nReproducing original stratified split...")

    # Same first split as split_three_way:
    # random_state=42, test_size=0.20.
    development_indices, _, development_y, _ = (
        train_test_split(
            indices,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
    )

    # Same second split:
    # random_state=43, validation_size=0.20.
    train_indices, val_indices, _, y_val = (
        train_test_split(
            development_indices,
            development_y,
            test_size=0.20,
            random_state=43,
            stratify=development_y,
        )
    )

    print("Training applicants:", len(train_indices))
    print("Validation applicants:", len(val_indices))

    # Select only training and validation records.
    train_df = df.iloc[train_indices]
    val_df = df.iloc[val_indices]

    X_train = train_df.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore",
    )

    X_val = val_df.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore",
    )

    y_train = train_df["TARGET"]
    y_val = val_df["TARGET"]

    # Retain validation demographics for fairness analysis.
    demographics = val_df[
        [
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ]
    ].copy()

    # Replace infinite values before imputation.
    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X_val = X_val.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    print("\nFitting preprocessing on training data only...")

    preprocessor = create_neural_network_preprocessor(
        X_train
    )

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_val_processed = preprocessor.transform(
        X_val
    )

    X_train_processed = X_train_processed.astype(
        np.float32
    )

    X_val_processed = X_val_processed.astype(
        np.float32
    )

    print("\nConverting sparse matrices to dense float32...")

    X_train_processed = X_train_processed.toarray()
    X_val_processed = X_val_processed.toarray()

    y_train = y_train.to_numpy(dtype=np.int32)
    y_val = y_val.to_numpy(dtype=np.int32)

    print("\n========== DATA SUMMARY ==========")

    print("Training shape:", X_train_processed.shape)
    print("Validation shape:", X_val_processed.shape)

    print("Training dtype:", X_train_processed.dtype)
    print("Validation dtype:", X_val_processed.dtype)

    print(
        "Training class distribution:",
        np.bincount(y_train),
    )

    print(
        "Validation class distribution:",
        np.bincount(y_val),
    )

    print(
        "Validation demographic records:",
        len(demographics),
    )

    return (
        X_train_processed,
        X_val_processed,
        y_train,
        y_val,
        demographics,
    )


# ============================================================
# INTERSECTIONAL GROUP CREATION
# ============================================================

def create_intersectional_groups(
    predictions,
    demographics,
):
    """Attach demographic groups to validation predictions."""

    results = predictions.merge(
        demographics,
        left_on="Applicant_ID",
        right_on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (results["_merge"] == "both").all():
        raise ValueError(
            "Some validation applicants could not be matched."
        )

    results.drop(columns=["_merge"], inplace=True)

    if not np.array_equal(
        results["Actual_Default"].to_numpy(),
        results["TARGET"].to_numpy(),
    ):
        raise ValueError(
            "Prediction targets do not match source targets."
        )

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
        raise ValueError(
            "Some validation applicants have invalid age groups."
        )

    return results


# ============================================================
# GROUP METRICS
# ============================================================

def calculate_group_metrics(
    seed,
    gender,
    age_group,
    group_data,
):
    """Calculate classification metrics for one group."""

    y_true = group_data[
        "Actual_Default"
    ].astype(int)

    y_pred = group_data[
        "Predicted_Class"
    ].astype(int)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    total = len(group_data)

    actual_positive = tp + fn
    actual_negative = tn + fp
    predicted_positive = tp + fp

    selection_rate = (
        predicted_positive / total
        if total else np.nan
    )

    tpr = (
        tp / actual_positive
        if actual_positive else np.nan
    )

    fpr = (
        fp / actual_negative
        if actual_negative else np.nan
    )

    precision = (
        tp / predicted_positive
        if predicted_positive else np.nan
    )

    f1_denominator = 2 * tp + fp + fn

    f1 = (
        2 * tp / f1_denominator
        if f1_denominator else np.nan
    )

    reasons = []

    if total < MIN_GROUP_SIZE:
        reasons.append("Insufficient total group support")

    if actual_positive < MIN_CLASS_COUNT:
        reasons.append("Insufficient actual positive support")

    if actual_negative < MIN_CLASS_COUNT:
        reasons.append("Insufficient actual negative support")

    return {
        "Seed": seed,
        "Gender": gender,
        "Age_Group": age_group,
        "Intersectional_Group": (
            f"{gender}_{age_group.replace(' ', '')}"
        ),
        "Applicant_Count": total,
        "Actual_Default_Count": actual_positive,
        "Actual_Non_Default_Count": actual_negative,
        "Selection_Rate": selection_rate,
        "True_Positive_Rate": tpr,
        "False_Positive_Rate": fpr,
        "Precision": precision,
        "Recall": tpr,
        "F1_Score": f1,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,
        "Eligible_For_Fairness_Comparison": not reasons,
        "Exclusion_Reason": "; ".join(reasons) if reasons else "None",
    }


# ============================================================
# FAIRNESS METRICS
# ============================================================

def calculate_fairness_summary(
    seed,
    group_metrics,
):
    """Calculate fairness gaps across eligible groups."""

    eligible = group_metrics[
        group_metrics["Eligible_For_Fairness_Comparison"]
    ].copy()

    if len(eligible) < 2:
        raise ValueError(
            f"Seed {seed}: fewer than two eligible groups."
        )

    selection = eligible["Selection_Rate"]
    tpr = eligible["True_Positive_Rate"]
    fpr = eligible["False_Positive_Rate"]

    dp_difference = selection.max() - selection.min()

    dp_ratio = (
        selection.min() / selection.max()
        if selection.max() > 0
        else np.nan
    )

    tpr_difference = tpr.max() - tpr.min()
    fpr_difference = fpr.max() - fpr.min()

    return {
        "Seed": seed,
        "Selected_Threshold": SELECTED_THRESHOLD,
        "Total_Intersectional_Groups": len(group_metrics),
        "Eligible_Groups": len(eligible),
        "Excluded_Groups": len(group_metrics) - len(eligible),
        "Total_Applicants_In_Eligible_Groups": int(
            eligible["Applicant_Count"].sum()
        ),
        "Demographic_Parity_Difference": dp_difference,
        "Demographic_Parity_Ratio": dp_ratio,
        "Equal_Opportunity_Difference": tpr_difference,
        "False_Positive_Rate_Difference": fpr_difference,
        "Equalized_Odds_Difference": max(
            tpr_difference,
            fpr_difference,
        ),
        "Mean_Group_Accuracy": (
            eligible.apply(
                lambda row: (
                    row["True_Negatives"]
                    + row["True_Positives"]
                ) / row["Applicant_Count"],
                axis=1,
            ).mean()
        ),
        "Mean_Group_F1": eligible["F1_Score"].mean(),
    }


# ============================================================
# MODEL TRAINING
# ============================================================

def train_and_evaluate_seed(
    seed,
    X_train,
    X_val,
    y_train,
    y_val,
    demographics,
    class_weights,
):
    """Train one model and evaluate validation performance."""

    print("\n" + "=" * 80)
    print(f"TRAINING MODEL WITH RANDOM SEED: {seed}")
    print("=" * 80)

    keras.backend.clear_session()
    gc.collect()

    # Set all supported random seeds for this run.
    tf.keras.utils.set_random_seed(seed)

    model = build_regularized_model(
        input_features=X_train.shape[1],
        dropout_rate=DROPOUT_RATE,
        l2_strength=L2_STRENGTH,
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=2,
        shuffle=True,
    )

    best_epoch = (
        int(np.argmax(history.history["val_auc"])) + 1
    )

    print("\nGenerating validation predictions...")

    probabilities = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0,
    ).ravel()

    predicted_classes = (
        probabilities >= SELECTED_THRESHOLD
    ).astype(int)

    performance = {
        "Seed": seed,
        "Best_Epoch": best_epoch,
        "Accuracy": accuracy_score(
            y_val,
            predicted_classes,
        ),
        "Precision": precision_score(
            y_val,
            predicted_classes,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_val,
            predicted_classes,
            zero_division=0,
        ),
        "F1_Score": f1_score(
            y_val,
            predicted_classes,
            zero_division=0,
        ),
        "ROC_AUC": roc_auc_score(
            y_val,
            probabilities,
        ),
        "Average_Precision": average_precision_score(
            y_val,
            probabilities,
        ),
    }

    predictions = pd.DataFrame({
        "Applicant_ID": demographics[
            "SK_ID_CURR"
        ].to_numpy(),
        "Actual_Default": y_val,
        "Predicted_Probability": probabilities,
        "Predicted_Class": predicted_classes,
    })

    results = create_intersectional_groups(
        predictions,
        demographics,
    )

    group_rows = []

    for gender in GENDER_LABELS:
        for age_group in AGE_LABELS:

            group_data = results[
                (results["CODE_GENDER"] == gender)
                & (results["Age_Group"] == age_group)
            ]

            group_rows.append(
                calculate_group_metrics(
                    seed,
                    gender,
                    age_group,
                    group_data,
                )
            )

    group_report = pd.DataFrame(group_rows)

    if len(group_report) != 12:
        raise ValueError(
            "Expected exactly 12 intersectional groups."
        )

    fairness = calculate_fairness_summary(
        seed,
        group_report,
    )

    print("\nValidation performance:")
    for key, value in performance.items():
        print(f"{key}: {value}")

    print("\nIntersectional fairness:")
    for key, value in fairness.items():
        print(f"{key}: {value}")

    del model
    del history
    gc.collect()
    keras.backend.clear_session()

    return performance, group_report, fairness


# ============================================================
# SEED STABILITY SUMMARY
# ============================================================

def create_stability_summary(performance, fairness):
    """Summarize mean, standard deviation and range across seeds."""

    combined = performance.merge(
        fairness,
        on="Seed",
        validate="one_to_one",
    )

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "Best_Epoch",
        "Demographic_Parity_Difference",
        "Demographic_Parity_Ratio",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
        "Equalized_Odds_Difference",
        "Mean_Group_Accuracy",
        "Mean_Group_F1",
    ]

    rows = []

    for metric in metrics:

        values = combined[metric]

        rows.append({
            "Metric": metric,
            "Mean": values.mean(),
            "Standard_Deviation": values.std(ddof=1),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Range": values.max() - values.min(),
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("INTERSECTIONAL MODEL SEED STABILITY EXPERIMENT")
    print("=" * 80)

    print("Seeds:", SEEDS)
    print("Selected threshold:", SELECTED_THRESHOLD)
    print("L2 strength:", L2_STRENGTH)
    print("Dropout rate:", DROPOUT_RATE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        X_train,
        X_val,
        y_train,
        y_val,
        demographics,
    ) = prepare_training_validation_data()

    # Calculate balanced class weights from training labels only.
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }

    print("\nTraining class weights:")
    print(class_weights)

    performance_rows = []
    group_reports = []
    fairness_rows = []

    for seed in SEEDS:

        performance, group_report, fairness = (
            train_and_evaluate_seed(
                seed,
                X_train,
                X_val,
                y_train,
                y_val,
                demographics,
                class_weights,
            )
        )

        performance_rows.append(performance)
        group_reports.append(group_report)
        fairness_rows.append(fairness)

    performance_report = pd.DataFrame(
        performance_rows
    )

    group_metrics_report = pd.concat(
        group_reports,
        ignore_index=True,
    )

    fairness_report = pd.DataFrame(
        fairness_rows
    )

    stability_summary = create_stability_summary(
        performance_report,
        fairness_report,
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    performance_report.to_csv(
        PERFORMANCE_PATH,
        index=False,
    )

    group_metrics_report.to_csv(
        GROUP_METRICS_PATH,
        index=False,
    )

    fairness_report.to_csv(
        FAIRNESS_PATH,
        index=False,
    )

    stability_summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("SEED PERFORMANCE COMPARISON")
    print("=" * 80)

    print(
        performance_report.round(4).to_string(
            index=False
        )
    )

    print("\n" + "=" * 80)
    print("INTERSECTIONAL FAIRNESS COMPARISON")
    print("=" * 80)

    print(
        fairness_report.round(4).to_string(
            index=False
        )
    )

    print("\n" + "=" * 80)
    print("ACROSS-SEED STABILITY SUMMARY")
    print("=" * 80)

    print(
        stability_summary.round(6).to_string(
            index=False
        )
    )

    print("\nOutput validation:")

    for path in [
        PERFORMANCE_PATH,
        GROUP_METRICS_PATH,
        FAIRNESS_PATH,
        SUMMARY_PATH,
    ]:

        saved = pd.read_csv(path)

        print(f"\n{path}")
        print("Shape:", saved.shape)
        print("Duplicate rows:", saved.duplicated().sum())

    print("\nExpected performance rows:", len(SEEDS))
    print("Actual performance rows:", len(performance_report))

    print(
        "Expected group metric rows:",
        len(SEEDS) * 12,
    )

    print(
        "Actual group metric rows:",
        len(group_metrics_report),
    )

    if len(performance_report) != len(SEEDS):
        raise ValueError("Unexpected performance report size.")

    if len(group_metrics_report) != len(SEEDS) * 12:
        raise ValueError("Unexpected group report size.")

    if len(fairness_report) != len(SEEDS):
        raise ValueError("Unexpected fairness report size.")

    print("\nIndependent test set: NOT USED.")
    print("Model training seed stability experiment completed.")


if __name__ == "__main__":
    main()