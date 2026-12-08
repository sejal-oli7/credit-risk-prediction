
"""
Neural Network Threshold Tuning
Home Credit Default Risk Prediction

Tunes the classification threshold of the class-weighted
neural network using validation data only.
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
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from src.neural_network_preprocessing import prepare_neural_network_data


def main():

    print("Loading and preprocessing data...")

    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_neural_network_data()

    print("\nPreparing validation data...")

    X_val = X_val.toarray().astype(np.float32, copy=False)
    y_val = np.asarray(y_val, dtype=np.int32)

    print(f"Validation shape: {X_val.shape}")

    print("\nLoading class-weighted neural network...")

    model = tf.keras.models.load_model(
        "models/neural_network_class_weighted.keras"
    )

    print("\nGenerating validation probabilities...")

    y_prob = model.predict(
        X_val,
        batch_size=512,
        verbose=1
    ).ravel()

    thresholds = np.arange(0.20, 0.81, 0.05)

    results = []

    print("\n========== THRESHOLD TUNING RESULTS ==========")

    for threshold in thresholds:

        y_pred = (y_prob >= threshold).astype(int)

        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(
            y_val, y_pred, zero_division=0
        )
        recall = recall_score(
            y_val, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_val, y_pred, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred, labels=[0, 1]
        ).ravel()

        results.append({
            "Threshold": round(float(threshold), 2),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "True Negatives": tn,
            "False Positives": fp,
            "False Negatives": fn,
            "True Positives": tp,
        })

    results_df = pd.DataFrame(results)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1 Score": "{:.4f}".format,
            }
        )
    )

    best_index = results_df["F1 Score"].idxmax()
    best_result = results_df.loc[best_index]

    print("\n========== BEST THRESHOLD ==========")
    print(f"Threshold: {best_result['Threshold']:.2f}")
    print(f"Accuracy: {best_result['Accuracy']:.4f}")
    print(f"Precision: {best_result['Precision']:.4f}")
    print(f"Recall: {best_result['Recall']:.4f}")
    print(f"F1 Score: {best_result['F1 Score']:.4f}")

    print("\n========== VALIDATION PROBABILITY METRICS ==========")
    print(f"ROC-AUC: {roc_auc_score(y_val, y_prob):.4f}")
    print(
        f"Average Precision: "
        f"{average_precision_score(y_val, y_prob):.4f}"
    )

    os.makedirs("reports", exist_ok=True)

    output_path = "reports/neural_network_threshold_results.csv"

    results_df.to_csv(output_path, index=False)

    print(f"\nThreshold results saved to {output_path}")
    print("\nNeural network threshold tuning completed!")


if __name__ == "__main__":

    tf.keras.utils.set_random_seed(42)
    main()
