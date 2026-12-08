
"""
Neural Network Training Visualization
Home Credit Default Risk Prediction

Visualizes training and validation loss and AUC.
"""

import os

import matplotlib.pyplot as plt
import tensorflow as tf

from src.neural_network_training import main


def main_visualization():

    print("Loading training history...")

    # Re-run baseline training to obtain its history.
    # The training script returns the Keras History object.
    history = main()

    os.makedirs("reports", exist_ok=True)

    epochs = range(1, len(history.history["loss"]) + 1)

    # ==========================================
    # 1. Training and Validation Loss
    # ==========================================

    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history.history["loss"],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history.history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.title("Neural Network Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Crossentropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "reports/neural_network_loss_curve.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # 2. Training and Validation AUC
    # ==========================================

    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history.history["auc"],
        marker="o",
        label="Training AUC"
    )

    plt.plot(
        epochs,
        history.history["val_auc"],
        marker="o",
        label="Validation AUC"
    )

    plt.title("Neural Network Training and Validation AUC")
    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "reports/neural_network_auc_curve.png",
        dpi=300
    )

    plt.close()

    print("\n========== VISUALIZATION RESULTS ==========")

    print("Saved: reports/neural_network_loss_curve.png")
    print("Saved: reports/neural_network_auc_curve.png")

    print("\nNeural network visualizations completed!")


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(42)
    main_visualization()
