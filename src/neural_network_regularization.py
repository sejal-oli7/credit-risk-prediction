
"""
Neural Network Regularization Experiment
Home Credit Default Risk Prediction

Compares Dropout and L2 regularization techniques
using the same deep neural network architecture.

Architecture: 254 -> 256 -> 128 -> 64 -> 1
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


def build_regularized_model(
    input_features,
    dropout_rate=0.0,
    l2_strength=0.0
):
    """
    Build a deep neural network with optional Dropout and L2.

    Parameters
    ----------
    input_features : int
        Number of input features.

    dropout_rate : float
        Dropout rate applied after hidden layers.

    l2_strength : float
        L2 regularization strength.

    Returns
    -------
    keras.Model
        Compiled neural network.
    """

    model = keras.Sequential(
        name="regularized_credit_risk_network"
    )

    model.add(
        keras.layers.Input(
            shape=(input_features,)
        )
    )

    regularizer = (
        keras.regularizers.l2(l2_strength)
        if l2_strength > 0
        else None
    )

    hidden_layers = [256, 128, 64]

    for index, neurons in enumerate(hidden_layers, start=1):

        model.add(
            keras.layers.Dense(
                neurons,
                activation="relu",
                kernel_regularizer=regularizer,
                name=f"hidden_layer_{index}"
            )
        )

        if dropout_rate > 0:

            model.add(
                keras.layers.Dropout(
                    dropout_rate,
                    name=f"dropout_{index}"
                )
            )

    model.add(
        keras.layers.Dense(
            1,
            activation="sigmoid",
            name="output_layer"
        )
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",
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

    X_train = X_train.toarray().astype(
        np.float32,
        copy=False
    )

    X_val = X_val.toarray().astype(
        np.float32,
        copy=False
    )

    y_train = np.asarray(
        y_train,
        dtype=np.int32
    )

    y_val = np.asarray(
        y_val,
        dtype=np.int32
    )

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

    # Same deep architecture for every configuration.
    configurations = {
        "No_Regularization": {
            "dropout_rate": 0.0,
            "l2_strength": 0.0,
        },

        "Dropout": {
            "dropout_rate": 0.3,
            "l2_strength": 0.0,
        },

        "L2": {
            "dropout_rate": 0.0,
            "l2_strength": 0.001,
        },

        "Dropout_L2": {
            "dropout_rate": 0.3,
            "l2_strength": 0.001,
        },
    }

    results = []

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    for name, config in configurations.items():

        print("\n" + "=" * 60)
        print(f"Training configuration: {name}")
        print("=" * 60)

        print(f"Dropout rate: {config['dropout_rate']}")
        print(f"L2 strength: {config['l2_strength']}")

        # Ensure reproducible initialization.
        tf.keras.utils.set_random_seed(42)

        model = build_regularized_model(
            input_features=X_train.shape[1],
            dropout_rate=config["dropout_rate"],
            l2_strength=config["l2_strength"]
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

        print(f"\nEvaluating {name}...")

        y_prob = model.predict(
            X_val,
            batch_size=512,
            verbose=0
        ).ravel()

        # Use the same threshold for every configuration.
        y_pred = (y_prob >= 0.50).astype(int)

        best_epoch = (
            int(np.argmax(history.history["val_auc"])) + 1
        )

        result = {
            "Configuration": name,
            "Dropout Rate": config["dropout_rate"],
            "L2 Strength": config["l2_strength"],
            "Parameters": model.count_params(),
            "Best Epoch": best_epoch,
            "Accuracy": accuracy_score(y_val, y_pred),
            "Precision": precision_score(
                y_val,
                y_pred,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val,
                y_pred,
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_val,
                y_pred,
                zero_division=0
            ),
            "ROC AUC": roc_auc_score(y_val, y_prob),
            "Average Precision": average_precision_score(
                y_val,
                y_prob
            ),
        }

        results.append(result)

        print(f"\n{name} validation results:")
        print(f"ROC-AUC: {result['ROC AUC']:.4f}")
        print(f"F1 Score: {result['F1 Score']:.4f}")
        print(f"Precision: {result['Precision']:.4f}")
        print(f"Recall: {result['Recall']:.4f}")

        model_path = (
            f"models/neural_network_regularized_{name.lower()}.keras"
        )

        model.save(model_path)

        print(f"Model saved to {model_path}")

        del model
        keras.backend.clear_session()

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC AUC",
        ascending=False
    )

    print("\n========== REGULARIZATION COMPARISON ==========")

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Dropout Rate": "{:.3f}".format,
                "L2 Strength": "{:.4f}".format,
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1 Score": "{:.4f}".format,
                "ROC AUC": "{:.4f}".format,
                "Average Precision": "{:.4f}".format,
            }
        )
    )

    best_configuration = results_df.iloc[0]

    print("\n========== BEST CONFIGURATION ==========")
    print(f"Configuration: {best_configuration['Configuration']}")
    print(f"ROC-AUC: {best_configuration['ROC AUC']:.4f}")
    print(f"F1 Score: {best_configuration['F1 Score']:.4f}")

    output_path = (
        "reports/neural_network_regularization_comparison.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nResults saved to {output_path}")
    print("\nRegularization experiment completed!")


if __name__ == "__main__":

    main()
