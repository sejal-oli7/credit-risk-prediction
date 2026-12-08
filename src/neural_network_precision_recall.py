
"""
Neural Network Precision-Recall Analysis
Home Credit Default Risk Prediction

Analyzes the precision-recall trade-off of the
class-weighted neural network using validation data.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    precision_recall_curve,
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

    print("\nCalculating precision-recall curve...")

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        y_prob
    )

    average_precision = average_precision_score(
        y_val,
        y_prob
    )

    print("\n========== PRECISION-RECALL RESULTS ==========")
    print(f"Average Precision: {average_precision:.4f}")
    print(f"Number of thresholds: {len(thresholds)}")
    print(f"Maximum precision: {precision.max():.4f}")
    print(f"Maximum recall: {recall.max():.4f}")

    # Find the curve point closest to the selected threshold.
    selected_threshold = 0.65

    selected_index = np.argmin(
        np.abs(thresholds - selected_threshold)
    )

    print("\n========== SELECTED THRESHOLD ANALYSIS ==========")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Precision: {precision[selected_index]:.4f}")
    print(f"Recall: {recall[selected_index]:.4f}")

    # Plot precision-recall curve.
    os.makedirs("reports", exist_ok=True)

    plt.figure(figsize=(9, 6))

    plt.plot(
        recall,
        precision,
        label=f"Neural Network (AP = {average_precision:.4f})"
    )

    plt.axvline(
        x=recall[selected_index],
        linestyle="--",
        label="Threshold 0.65 Recall"
    )

    plt.axhline(
        y=precision[selected_index],
        linestyle=":",
        label="Threshold 0.65 Precision"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Neural Network Precision-Recall Curve")

    plt.xlim(0, 1)
    plt.ylim(0, 1.05)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = "reports/neural_network_precision_recall_curve.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nPrecision-recall curve saved to {output_path}")

    print("\nPrecision-recall analysis completed!")


if __name__ == "__main__":

    tf.keras.utils.set_random_seed(42)
    main()
