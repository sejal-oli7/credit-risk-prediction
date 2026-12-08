
"""
Final Neural Network Model Selection
Home Credit Default Risk Prediction

Evaluates all saved neural network candidates
using the same validation dataset.

Selection criteria:
1. ROC-AUC (primary)
2. Average Precision (secondary)

The independent test set is not used for selection.
"""

import os
import gc

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)


THRESHOLD = 0.50

MODEL_CANDIDATES = {
    "Baseline": "models/neural_network_baseline.keras",

    "Class Weighted": (
        "models/neural_network_class_weighted.keras"
    ),

    "Small Architecture": (
        "models/neural_network_small_architecture.keras"
    ),

    "Baseline Architecture": (
        "models/neural_network_baseline_architecture.keras"
    ),

    "Deep Architecture": (
        "models/neural_network_deep_architecture.keras"
    ),

    "No Regularization": (
        "models/neural_network_regularized_no_regularization.keras"
    ),

    "Dropout": (
        "models/neural_network_regularized_dropout.keras"
    ),

    "L2 Regularization": (
        "models/neural_network_regularized_l2.keras"
    ),

    "Dropout + L2": (
        "models/neural_network_regularized_dropout_l2.keras"
    ),
}

OUTPUT_PATH = (
    "reports/neural_network_final_model_selection.csv"
)


def evaluate_candidate(name, model_path, X_val, y_val):
    """Load one model and calculate validation metrics."""

    print("\n" + "=" * 65)
    print(f"Evaluating: {name}")
    print("=" * 65)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = keras.models.load_model(model_path)

    probabilities = model.predict(
        X_val,
        batch_size=512,
        verbose=0
    ).ravel()

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    results = {
        "Model": name,
        "Model Path": model_path,
        "Parameters": model.count_params(),
        "Threshold": THRESHOLD,
        "Accuracy": accuracy_score(
            y_val,
            predictions
        ),
        "Precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_val,
            predictions,
            zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_val,
            probabilities
        ),
        "Average Precision": average_precision_score(
            y_val,
            probabilities
        ),
    }

    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "Average Precision",
    ]:
        print(f"{metric}: {results[metric]:.4f}")

    print(f"Parameters: {results['Parameters']:,}")

    del model
    del probabilities
    del predictions

    keras.backend.clear_session()
    gc.collect()

    return results


def main():

    tf.keras.utils.set_random_seed(42)

    print("=" * 65)
    print("FINAL NEURAL NETWORK MODEL SELECTION")
    print("=" * 65)

    # 1. Check all model files.

    print("\nChecking candidate models...")

    for name, path in MODEL_CANDIDATES.items():

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} model missing: {path}"
            )

        print(f"Found: {name}")

    # 2. Prepare the common validation dataset.

    print("\nPreparing validation dataset...")

    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_neural_network_data()

    print("\nConverting validation features to dense format...")

    X_val = X_val.toarray().astype(
        np.float32,
        copy=False
    )

    y_val = np.asarray(
        y_val,
        dtype=np.int32
    )

    print("Validation shape:", X_val.shape)

    # 3. Evaluate all candidates.

    results = []

    for name, model_path in MODEL_CANDIDATES.items():

        result = evaluate_candidate(
            name,
            model_path,
            X_val,
            y_val
        )

        results.append(result)

    # 4. Compare candidates.

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["ROC AUC", "Average Precision"],
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "Validation Rank",
        range(1, len(results_df) + 1)
    )

    print("\n" + "=" * 90)
    print("FINAL NEURAL NETWORK VALIDATION COMPARISON")
    print("=" * 90)

    print(
        results_df[
            [
                "Validation Rank",
                "Model",
                "Parameters",
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC AUC",
                "Average Precision",
            ]
        ].to_string(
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

    # 5. Select the best model using validation ROC-AUC.

    best_model = results_df.iloc[0]

    print("\n" + "=" * 65)
    print("SELECTED NEURAL NETWORK MODEL")
    print("=" * 65)

    print(f"Model: {best_model['Model']}")
    print(f"Path: {best_model['Model Path']}")
    print(f"ROC-AUC: {best_model['ROC AUC']:.4f}")
    print(
        f"Average Precision: "
        f"{best_model['Average Precision']:.4f}"
    )
    print(f"F1 Score: {best_model['F1 Score']:.4f}")

    # 6. Save validation comparison.

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(f"\nResults saved to: {OUTPUT_PATH}")

    print("\nFinal model selection completed!")

    # Release validation data.

    del X_val
    del X_train
    del X_test
    del y_val
    del y_train
    del y_test
    del preprocessor

    gc.collect()


if __name__ == "__main__":

    main()
