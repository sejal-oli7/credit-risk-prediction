
"""
Neural Network Architecture Comparison
Home Credit Default Risk Prediction

Compares three neural network architectures using
the same training and validation datasets.
"""

import os

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from src.neural_network_preprocessing import prepare_neural_network_data


def build_architecture(input_features, hidden_layers):

    model = keras.Sequential()

    model.add(
        keras.layers.Input(shape=(input_features,))
    )

    for neurons in hidden_layers:

        model.add(
            keras.layers.Dense(
                neurons,
                activation="relu"
            )
        )

    model.add(
        keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ]
    )

    return model


def main():

    tf.keras.utils.set_random_seed(42)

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

    print("\nConverting training and validation data...")

    X_train = X_train.toarray().astype(np.float32, copy=False)
    X_val = X_val.toarray().astype(np.float32, copy=False)

    y_train = np.asarray(y_train, dtype=np.int32)
    y_val = np.asarray(y_val, dtype=np.int32)

    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")

    # Calculate class weights using training labels only.
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }

    print("\nClass weights:")
    print(class_weights)

    architectures = {
        "Small": [64, 32],
        "Baseline": [128, 64],
        "Deep": [256, 128, 64],
    }

    results = []

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    for name, hidden_layers in architectures.items():

        print("\n" + "=" * 55)
        print(f"Training architecture: {name}")
        print(f"Hidden layers: {hidden_layers}")
        print("=" * 55)

        # Reset seed so experiments use reproducible initialization.
        tf.keras.utils.set_random_seed(42)

        model = build_architecture(
            input_features=X_train.shape[1],
            hidden_layers=hidden_layers
        )

        model.summary()

        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=20,
            batch_size=512,
            class_weight=class_weights,
            callbacks=[early_stopping],
            verbose=2,
            shuffle=True
        )

        print(f"\nEvaluating {name} architecture...")

        y_prob = model.predict(
            X_val,
            batch_size=512,
            verbose=0
        ).ravel()

        # Use the same threshold for a fair comparison.
        y_pred = (y_prob >= 0.50).astype(int)

        result = {
            "Architecture": name,
            "Hidden Layers": str(hidden_layers),
            "Parameters": model.count_params(),
            "Best Epoch": int(np.argmax(history.history["val_auc"])) + 1,
            "Accuracy": accuracy_score(y_val, y_pred),
            "Precision": precision_score(
                y_val, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, y_pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, y_pred, zero_division=0
            ),
            "ROC AUC": roc_auc_score(y_val, y_prob),
            "Average Precision": average_precision_score(
                y_val, y_prob
            ),
        }

        results.append(result)

        print(f"\n{name} validation ROC-AUC: {result['ROC AUC']:.4f}")
        print(f"{name} validation F1-score: {result['F1 Score']:.4f}")

        model_path = f"models/neural_network_{name.lower()}_architecture.keras"

        model.save(model_path)

        print(f"Model saved to {model_path}")

        del model
        keras.backend.clear_session()

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC AUC",
        ascending=False
    )

    print("\n========== ARCHITECTURE COMPARISON ==========")

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1 Score": "{:.4f}".format,
                "ROC AUC": "{:.4f}".format,
                "Average Precision": "{:.4f}".format,
            }
        )
    )

    best_model = results_df.iloc[0]

    print("\n========== BEST ARCHITECTURE ==========")
    print(f"Architecture: {best_model['Architecture']}")
    print(f"ROC-AUC: {best_model['ROC AUC']:.4f}")
    print(f"F1 Score: {best_model['F1 Score']:.4f}")

    output_path = "reports/neural_network_architecture_comparison.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nComparison saved to {output_path}")
    print("\nArchitecture comparison completed!")


if __name__ == "__main__":

    main()
