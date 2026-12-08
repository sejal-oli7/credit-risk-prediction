
"""
Neural Network Training with Class Weights
Home Credit Default Risk Prediction

Handles class imbalance by assigning higher penalty
to mistakes made on the minority default class.
"""

import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)
from src.neural_network_model import build_neural_network


def main():

    print("Loading and preprocessing dataset...\n")

    tf.keras.utils.set_random_seed(42)

    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_neural_network_data()

    print("\nConverting training and validation data...")

    X_train = X_train.toarray().astype(np.float32, copy=False)
    X_val = X_val.toarray().astype(np.float32, copy=False)

    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    # Calculate balanced class weights.
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weights = {
        int(class_label): float(weight)
        for class_label, weight in zip(classes, weights)
    }

    print("\n========== CLASS WEIGHTS ==========")

    for class_label, weight in class_weights.items():
        print(f"Class {class_label}: {weight:.4f}")

    # Build the neural network.
    print("\nBuilding weighted neural network...")

    model = build_neural_network(
        input_features=X_train.shape[1]
    )

    model.summary()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    print("\n========== TRAINING ==========")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=512,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=1,
    )

    best_epoch = int(np.argmax(history.history["val_auc"])) + 1
    best_val_auc = max(history.history["val_auc"])

    print("\n========== TRAINING RESULTS ==========")
    print("Best epoch:", best_epoch)
    print(f"Best validation AUC: {best_val_auc:.4f}")

    model.save("models/neural_network_class_weighted.keras")

    print(
        "\nWeighted neural network saved successfully:"
        "\nmodels/neural_network_class_weighted.keras"
    )


if __name__ == "__main__":
    main()
