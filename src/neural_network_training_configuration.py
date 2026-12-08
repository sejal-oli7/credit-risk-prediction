
"""
Neural Network Training Configuration Experiment
Home Credit Default Risk Prediction

Compares learning rates and batch sizes using
the same architecture and validation dataset.
"""

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)
from src.neural_network_model import build_neural_network


RANDOM_STATE = 42
EPOCHS = 20

CONFIGURATIONS = [
    {"name": "LR_0.001_BS_512", "learning_rate": 0.001, "batch_size": 512},
    {"name": "LR_0.0005_BS_512", "learning_rate": 0.0005, "batch_size": 512},
    {"name": "LR_0.001_BS_1024", "learning_rate": 0.001, "batch_size": 1024},
    {"name": "LR_0.0005_BS_1024", "learning_rate": 0.0005, "batch_size": 1024},
]


def main():
    tf.keras.utils.set_random_seed(RANDOM_STATE)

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

    # Convert sparse matrices to dense float32 arrays.
    X_train = X_train.toarray().astype(np.float32, copy=False)
    X_val = X_val.toarray().astype(np.float32, copy=False)

    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)

    # Calculate class weights using training labels only.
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

    print("\nClass weights:")
    print(class_weights)

    results = []

    for config in CONFIGURATIONS:
        print("\n" + "=" * 60)
        print(f"Configuration: {config['name']}")
        print("=" * 60)

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_STATE)

        model = build_neural_network(
            input_features=X_train.shape[1]
        )

        # Update optimizer learning rate.
        model.optimizer.learning_rate.assign(
            config["learning_rate"]
        )

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=config["batch_size"],
            class_weight=class_weights,
            callbacks=[early_stopping],
            verbose=1,
        )

        # Evaluate restored best weights on validation data.
        evaluation = model.evaluate(
            X_val,
            y_val,
            verbose=0,
            return_dict=True,
        )

        best_epoch = (
            int(np.argmax(history.history["val_auc"])) + 1
        )

        results.append({
            "Configuration": config["name"],
            "Learning_Rate": config["learning_rate"],
            "Batch_Size": config["batch_size"],
            "Best_Epoch": best_epoch,
            "Validation_Loss": evaluation["loss"],
            "Validation_Accuracy": evaluation["accuracy"],
            "Validation_ROC_AUC": evaluation["auc"],
            "Validation_Precision": evaluation["precision"],
            "Validation_Recall": evaluation["recall"],
        })

        print(f"\nBest epoch: {best_epoch}")
        print(f"Validation ROC-AUC: {evaluation['auc']:.4f}")

        del model

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Validation_ROC_AUC",
        ascending=False,
    )

    print("\n" + "=" * 70)
    print("LEARNING RATE AND BATCH SIZE COMPARISON")
    print("=" * 70)

    print(results_df.to_string(index=False))

    results_df.to_csv(
        "reports/neural_network_training_configuration.csv",
        index=False,
    )

    print(
        "\nResults saved to "
        "reports/neural_network_training_configuration.csv"
    )


if __name__ == "__main__":
    main()
