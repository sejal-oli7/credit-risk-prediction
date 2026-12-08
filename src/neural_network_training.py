
"""
Baseline Neural Network Training
Home Credit Default Risk Prediction

Trains the baseline neural network using training data
and monitors performance on validation data.
"""

import os

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.neural_network_model import build_neural_network
from src.neural_network_preprocessing import prepare_neural_network_data


def main():

    print("Loading and preprocessing data...")

    # Receive all seven values returned by preprocessing.
    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_neural_network_data()

    print("\nConverting training and validation data to dense arrays...")

    # Convert sparse matrices to dense float32 arrays for Keras.
    X_train = X_train.toarray().astype(np.float32, copy=False)
    X_val = X_val.toarray().astype(np.float32, copy=False)

    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)

    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")

    print("\nBuilding neural network...")

    model = build_neural_network(
        input_features=X_train.shape[1]
    )

    # Stop training if validation AUC does not improve.
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    print("\nStarting baseline neural network training...")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=512,
        callbacks=[early_stopping],
        verbose=2,
        shuffle=True
    )

    print("\n========== TRAINING RESULTS ==========")

    best_epoch = int(np.argmax(history.history["val_auc"])) + 1
    best_val_auc = max(history.history["val_auc"])

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation AUC: {best_val_auc:.4f}")

    print("\nFinal recorded metrics:")

    for metric, values in history.history.items():
        print(f"{metric}: {values[-1]:.4f}")

    # Save the trained neural network.
    os.makedirs("models", exist_ok=True)

    model.save("models/neural_network_baseline.keras")

    print("\nModel saved to models/neural_network_baseline.keras")

    print("\nBaseline neural network training completed!")


if __name__ == "__main__":

    tf.keras.utils.set_random_seed(42)

    main()
