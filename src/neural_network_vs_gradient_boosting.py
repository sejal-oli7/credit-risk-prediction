
"""
Neural Network vs Gradient Boosting Comparison
Home Credit Default Risk Prediction

Compares a regularized neural network against
the existing HistGradientBoostingClassifier.

Evaluation uses validation data only.
The independent test set is not used for model selection.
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
    confusion_matrix,
    classification_report,
)

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import train_gradient_boosting
from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)


RANDOM_STATE = 42
THRESHOLD = 0.50

NN_MODEL_PATH = "models/neural_network_regularized_l2.keras"

OUTPUT_PATH = "reports/neural_network_vs_gradient_boosting.csv"


def evaluate_model(name, y_true, y_prob):
    """Calculate validation metrics for a model."""

    y_pred = (y_prob >= THRESHOLD).astype(int)

    results = {
        "Model": name,
        "Threshold": THRESHOLD,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_true, y_prob),
        "Average Precision": average_precision_score(
            y_true,
            y_prob
        ),
    }

    print("\n" + "=" * 60)
    print(f"{name} - VALIDATION RESULTS")
    print("=" * 60)

    for metric, value in results.items():

        if isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Non-Default", "Default"],
            zero_division=0
        )
    )

    return results


def main():

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    print("=" * 60)
    print("NEURAL NETWORK VS GRADIENT BOOSTING")
    print("=" * 60)

    # 1. Check Neural Network model.

    if not os.path.exists(NN_MODEL_PATH):
        raise FileNotFoundError(
            f"Neural Network model not found: {NN_MODEL_PATH}"
        )

    print("\nNeural Network model found.")

    # 2. Prepare Neural Network data.

    print("\nPreparing Neural Network data...")

    (
        nn_preprocessor,
        X_train_nn,
        X_val_nn,
        X_test_nn,
        y_train_nn,
        y_val_nn,
        y_test_nn,
    ) = prepare_neural_network_data()

    print("\nConverting validation data to dense format...")

    X_val_nn = X_val_nn.toarray().astype(
        np.float32,
        copy=False
    )

    y_val = np.asarray(
        y_val_nn,
        dtype=np.int32
    )

    print("Neural Network validation shape:", X_val_nn.shape)

    # 3. Load and evaluate Neural Network.

    print("\nLoading trained Neural Network...")

    nn_model = keras.models.load_model(NN_MODEL_PATH)

    print("\nGenerating Neural Network predictions...")

    nn_probabilities = nn_model.predict(
        X_val_nn,
        batch_size=512,
        verbose=1
    ).ravel()

    nn_results = evaluate_model(
        "Neural Network (L2 Regularization)",
        y_val,
        nn_probabilities
    )

    # 4. Release Neural Network resources.

    del nn_model
    del X_val_nn
    del X_train_nn
    del X_test_nn
    del nn_preprocessor
    del nn_probabilities
    del y_train_nn
    del y_val_nn
    del y_test_nn

    keras.backend.clear_session()
    gc.collect()

    # 5. Load raw data for Gradient Boosting.

    print("\nLoading raw dataset for Gradient Boosting...")

    df = pd.read_csv(
        "data/raw/application_train.csv"
    )

    print("Original dataset shape:", df.shape)

    print("\nApplying feature engineering...")

    df = create_features(df)

    print("\nCreating the same three-way split...")

    (
        X_train_gb,
        X_val_gb,
        X_test_gb,
        y_train_gb,
        y_val_gb,
        y_test_gb,
    ) = split_three_way(df)

    X_train_gb = X_train_gb.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_val_gb = X_val_gb.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # 6. Train Gradient Boosting.

    print("\nTraining Gradient Boosting model...")

    gb_model = train_gradient_boosting(
        X_train_gb,
        y_train_gb
    )

    print("\nGenerating Gradient Boosting predictions...")

    gb_probabilities = gb_model.predict_proba(
        X_val_gb
    )[:, 1]

    gb_results = evaluate_model(
        "Gradient Boosting",
        np.asarray(y_val_gb, dtype=np.int32),
        gb_probabilities
    )

    # 7. Compare both models.

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    results_df = pd.DataFrame([
        nn_results,
        gb_results
    ])

    results_df = results_df.sort_values(
        by="ROC AUC",
        ascending=False
    )

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Threshold": "{:.2f}".format,
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1 Score": "{:.4f}".format,
                "ROC AUC": "{:.4f}".format,
                "Average Precision": "{:.4f}".format,
            }
        )
    )

    # 8. Save comparison results.

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(f"\nComparison saved to: {OUTPUT_PATH}")

    print("\nBest model by validation ROC-AUC:")

    best_model = results_df.iloc[0]

    print(f"Model: {best_model['Model']}")
    print(f"ROC-AUC: {best_model['ROC AUC']:.4f}")
    print(
        f"Average Precision: "
        f"{best_model['Average Precision']:.4f}"
    )

    print("\nModel comparison completed!")


if __name__ == "__main__":
    main()
