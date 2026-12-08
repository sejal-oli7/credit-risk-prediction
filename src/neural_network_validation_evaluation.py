
"""
Neural Network Validation Evaluation
Home Credit Default Risk Prediction

Compares baseline and class-weighted neural networks
using the same validation dataset.

Test data is not used in this experiment.
"""

import os

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)


RANDOM_STATE = 42
THRESHOLD = 0.50


def evaluate_model(model, X_val, y_val, model_name):

    print(f"\n========== {model_name.upper()} ==========")

    # Predict default probabilities.
    probabilities = model.predict(
        X_val,
        batch_size=512,
        verbose=0,
    ).ravel()

    # Convert probabilities into binary predictions.
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_val, probabilities)
    avg_precision = average_precision_score(
        y_val, probabilities
    )

    matrix = confusion_matrix(y_val, predictions)

    print(f"Threshold: {THRESHOLD:.2f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            target_names=["Non-Default", "Default"],
            zero_division=0,
        )
    )

    return {
        "Model": model_name,
        "Threshold": THRESHOLD,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "Average Precision": avg_precision,
    }


def main():

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    print("Loading validation data...")

    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_neural_network_data()

    # Only validation data is needed.
    X_val = X_val.toarray().astype(
        np.float32,
        copy=False,
    )

    y_val = np.asarray(y_val, dtype=np.int32)

    print("\nValidation shape:", X_val.shape)
    print("Validation samples:", len(y_val))

    print("\nLoading saved neural network models...")

    baseline_path = "models/neural_network_baseline.keras"
    weighted_path = "models/neural_network_class_weighted.keras"

    if not os.path.exists(baseline_path):
        raise FileNotFoundError(
            f"Baseline model not found: {baseline_path}"
        )

    if not os.path.exists(weighted_path):
        raise FileNotFoundError(
            f"Weighted model not found: {weighted_path}"
        )

    baseline_model = tf.keras.models.load_model(
        baseline_path
    )

    weighted_model = tf.keras.models.load_model(
        weighted_path
    )

    results = []

    results.append(
        evaluate_model(
            baseline_model,
            X_val,
            y_val,
            "Baseline Neural Network",
        )
    )

    results.append(
        evaluate_model(
            weighted_model,
            X_val,
            y_val,
            "Class-Weighted Neural Network",
        )
    )

    comparison = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False))

    os.makedirs("reports", exist_ok=True)

    output_path = (
        "reports/neural_network_validation_comparison.csv"
    )

    comparison.to_csv(output_path, index=False)

    print(f"\nComparison saved to {output_path}")

    print("\nValidation evaluation completed!")


if __name__ == "__main__":
    main()
