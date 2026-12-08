
"""
Final Neural Network Test Evaluation
Home Credit Default Risk Prediction

1. Select classification threshold using validation data.
2. Freeze the selected threshold.
3. Evaluate the selected L2 Neural Network once on
   the independent test dataset.

The test dataset is never used for model or threshold selection.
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
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)

from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)


MODEL_PATH = "models/neural_network_regularized_l2.keras"

METRICS_PATH = (
    "reports/neural_network_final_test_evaluation.csv"
)

CONFUSION_MATRIX_PATH = (
    "reports/neural_network_final_test_confusion_matrix.csv"
)

CLASSIFICATION_REPORT_PATH = (
    "reports/neural_network_final_test_classification_report.csv"
)


def select_validation_threshold(y_val, probabilities):
    """
    Select the threshold that maximizes validation F1 score.
    The independent test dataset is not involved.
    """

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        probabilities
    )

    # The final precision/recall values have no corresponding
    # threshold, so exclude them when calculating F1.
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = (
        2 * precision * recall
        / (precision + recall + 1e-10)
    )

    best_index = np.argmax(f1_scores)

    best_threshold = thresholds[best_index]
    best_f1 = f1_scores[best_index]

    return (
        float(best_threshold),
        float(precision[best_index]),
        float(recall[best_index]),
        float(best_f1),
    )


def main():

    tf.keras.utils.set_random_seed(42)

    print("=" * 75)
    print("FINAL NEURAL NETWORK INDEPENDENT TEST EVALUATION")
    print("=" * 75)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Selected model not found: {MODEL_PATH}"
        )

    # --------------------------------------------------
    # 1. Prepare the datasets
    # --------------------------------------------------

    print("\nPreparing datasets...")

    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_neural_network_data()

    y_val = np.asarray(y_val, dtype=np.int32)
    y_test = np.asarray(y_test, dtype=np.int32)

    print("\nConverting validation and test features to dense format...")

    X_val = X_val.toarray().astype(
        np.float32,
        copy=False
    )

    X_test = X_test.toarray().astype(
        np.float32,
        copy=False
    )

    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)

    # --------------------------------------------------
    # 2. Load the selected L2 model
    # --------------------------------------------------

    print("\nLoading selected Neural Network model...")

    print("Model:", MODEL_PATH)

    model = keras.models.load_model(MODEL_PATH)

    print("Parameters:", f"{model.count_params():,}")

    # --------------------------------------------------
    # 3. Select threshold using validation data only
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION THRESHOLD SELECTION")
    print("=" * 75)

    print("\nGenerating validation probabilities...")

    validation_probabilities = model.predict(
        X_val,
        batch_size=512,
        verbose=0
    ).ravel()

    (
        best_threshold,
        validation_precision,
        validation_recall,
        validation_f1,
    ) = select_validation_threshold(
        y_val,
        validation_probabilities
    )

    print(f"\nSelected threshold: {best_threshold:.6f}")
    print(f"Validation precision: {validation_precision:.4f}")
    print(f"Validation recall: {validation_recall:.4f}")
    print(f"Validation F1 score: {validation_f1:.4f}")

    print("\nThreshold is now frozen.")
    print("The test dataset will not be used for threshold tuning.")

    # --------------------------------------------------
    # 4. Final independent test evaluation
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL INDEPENDENT TEST RESULTS")
    print("=" * 75)

    print("\nGenerating test probabilities...")

    test_probabilities = model.predict(
        X_test,
        batch_size=512,
        verbose=0
    ).ravel()

    # Apply the threshold selected from validation data.
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    # Calculate test metrics.
    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    test_precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    test_recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    test_roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    test_average_precision = average_precision_score(
        y_test,
        test_probabilities
    )

    # --------------------------------------------------
    # 5. Print final metrics
    # --------------------------------------------------

    print("\nSelected threshold:", f"{best_threshold:.6f}")

    print("\nAccuracy:", f"{test_accuracy:.4f}")
    print("Precision:", f"{test_precision:.4f}")
    print("Recall:", f"{test_recall:.4f}")
    print("F1 Score:", f"{test_f1:.4f}")
    print("ROC-AUC:", f"{test_roc_auc:.4f}")
    print("Average Precision:", f"{test_average_precision:.4f}")

    # --------------------------------------------------
    # 6. Confusion matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions
    )

    print("\n" + "=" * 75)
    print("CONFUSION MATRIX")
    print("=" * 75)

    print("\n                 Predicted")
    print("                 Non-Default  Default")
    print(f"Actual Non-Default  {cm[0, 0]:>10,}  {cm[0, 1]:>7,}")
    print(f"Actual Default     {cm[1, 0]:>10,}  {cm[1, 1]:>7,}")

    # --------------------------------------------------
    # 7. Classification report
    # --------------------------------------------------

    report = classification_report(
        y_test,
        test_predictions,
        target_names=[
            "Non-Default",
            "Default"
        ],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    print("\n" + "=" * 75)
    print("CLASSIFICATION REPORT")
    print("=" * 75)

    print(
        report_df.to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # --------------------------------------------------
    # 8. Save final evaluation results
    # --------------------------------------------------

    os.makedirs("reports", exist_ok=True)

    metrics = {
        "Model": "L2 Regularization Neural Network",
        "Model Path": MODEL_PATH,
        "Threshold": best_threshold,
        "Validation F1 at Selected Threshold": validation_f1,
        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1 Score": test_f1,
        "Test ROC AUC": test_roc_auc,
        "Test Average Precision": test_average_precision,
        "True Negatives": int(cm[0, 0]),
        "False Positives": int(cm[0, 1]),
        "False Negatives": int(cm[1, 0]),
        "True Positives": int(cm[1, 1]),
    }

    pd.DataFrame([metrics]).to_csv(
        METRICS_PATH,
        index=False
    )

    confusion_df = pd.DataFrame(
        cm,
        index=["Actual Non-Default", "Actual Default"],
        columns=["Predicted Non-Default", "Predicted Default"]
    )

    confusion_df.to_csv(CONFUSION_MATRIX_PATH)

    report_df.to_csv(CLASSIFICATION_REPORT_PATH)

    print("\n" + "=" * 75)
    print("SAVED FINAL TEST REPORTS")
    print("=" * 75)

    print(METRICS_PATH)
    print(CONFUSION_MATRIX_PATH)
    print(CLASSIFICATION_REPORT_PATH)

    print("\nFinal independent test evaluation completed!")

    # --------------------------------------------------
    # 9. Release memory
    # --------------------------------------------------

    del model
    del X_train
    del X_val
    del X_test
    del y_train
    del y_val
    del y_test
    del validation_probabilities
    del test_probabilities
    del test_predictions
    del preprocessor

    keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    main()
