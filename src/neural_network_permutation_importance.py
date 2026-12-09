
"""
Neural Network Permutation Feature Importance
Home Credit Default Risk Prediction

Measures the decrease in validation ROC-AUC and Average Precision
when individual preprocessed features are randomly shuffled.

Uses validation data only. The independent test set is not used.
"""

import os
import gc

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from sklearn.model_selection import train_test_split

from src.neural_network_preprocessing import (
    prepare_neural_network_data,
)


MODEL_PATH = "models/neural_network_regularized_l2.keras"

OUTPUT_PATH = (
    "reports/neural_network_permutation_importance.csv"
)

SAMPLE_SIZE = 10000
N_REPEATS = 3
RANDOM_STATE = 42
BATCH_SIZE = 512


def main():

    print("=" * 70)
    print("NEURAL NETWORK PERMUTATION FEATURE IMPORTANCE")
    print("=" * 70)

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    # 1. Check selected model.

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Selected model not found: {MODEL_PATH}"
        )

    print("\nLoading selected L2 Neural Network...")

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Model loaded successfully.")
    print("Model parameters:", f"{model.count_params():,}")

    # 2. Prepare validation data.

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

    # Release data that is not required for this experiment.

    del X_train, X_test
    del y_train, y_test

    gc.collect()

    # 3. Retrieve transformed feature names.

    feature_names = preprocessor.get_feature_names_out()

    # 4. Select a stratified validation sample.

    y_val_array = np.asarray(
        y_val,
        dtype=np.int32
    )

    all_indices = np.arange(len(y_val_array))

    if SAMPLE_SIZE > len(y_val_array):
        raise ValueError(
            "Sample size exceeds validation dataset size."
        )

    validation_indices, _ = train_test_split(
        all_indices,
        train_size=SAMPLE_SIZE,
        stratify=y_val_array,
        random_state=RANDOM_STATE
    )

    print("\nSelected validation sample:", SAMPLE_SIZE)

    X_sample = X_val[validation_indices].toarray().astype(
        np.float32,
        copy=False
    )

    y_sample = y_val_array[validation_indices]

    del X_val, y_val, preprocessor
    gc.collect()

    print("Validation sample shape:", X_sample.shape)
    print("Feature count:", X_sample.shape[1])

    # Verify feature names and model input dimensions.

    if len(feature_names) != X_sample.shape[1]:
        raise ValueError(
            "Feature names count does not match input feature count."
        )

    if model.input_shape[-1] != X_sample.shape[1]:
        raise ValueError(
            "Model input dimensions do not match validation data."
        )

    # 5. Baseline validation performance.

    print("\nCalculating baseline performance...")

    baseline_probabilities = model.predict(
        X_sample,
        batch_size=BATCH_SIZE,
        verbose=0
    ).ravel()

    baseline_roc_auc = roc_auc_score(
        y_sample,
        baseline_probabilities
    )

    baseline_average_precision = average_precision_score(
        y_sample,
        baseline_probabilities
    )

    print("\n========== BASELINE PERFORMANCE ==========")

    print(f"ROC-AUC: {baseline_roc_auc:.4f}")

    print(
        "Average Precision:",
        f"{baseline_average_precision:.4f}"
    )

    # 6. Permute each feature.

    print("\nStarting permutation experiments...")

    rng = np.random.default_rng(RANDOM_STATE)

    feature_count = X_sample.shape[1]

    results = []

    for feature_index in range(feature_count):

        roc_auc_drops = []
        average_precision_drops = []

        for repeat in range(N_REPEATS):

            # Copy original validation sample.

            X_permuted = X_sample.copy()

            # Shuffle one feature while preserving other features.

            shuffled_indices = rng.permutation(
                len(X_permuted)
            )

            X_permuted[:, feature_index] = (
                X_sample[
                    shuffled_indices,
                    feature_index
                ]
            )

            # Evaluate shuffled data.

            permuted_probabilities = model.predict(
                X_permuted,
                batch_size=BATCH_SIZE,
                verbose=0
            ).ravel()

            permuted_roc_auc = roc_auc_score(
                y_sample,
                permuted_probabilities
            )

            permuted_average_precision = (
                average_precision_score(
                    y_sample,
                    permuted_probabilities
                )
            )

            # Importance = baseline score - shuffled score.

            roc_auc_drops.append(
                baseline_roc_auc - permuted_roc_auc
            )

            average_precision_drops.append(
                baseline_average_precision
                - permuted_average_precision
            )

            del X_permuted
            del permuted_probabilities

        # Store feature name and importance scores.

        results.append({
            "Feature Index": feature_index,
            "Feature": feature_names[feature_index],
            "ROC-AUC Importance Mean": np.mean(
                roc_auc_drops
            ),
            "ROC-AUC Importance Std": np.std(
                roc_auc_drops
            ),
            "Average Precision Importance Mean": np.mean(
                average_precision_drops
            ),
            "Average Precision Importance Std": np.std(
                average_precision_drops
            ),
        })

        if (feature_index + 1) % 10 == 0:
            print(
                f"Completed {feature_index + 1}"
                f" / {feature_count} features"
            )

    # 7. Save and rank results.

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC-AUC Importance Mean",
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "ROC-AUC Rank",
        range(1, len(results_df) + 1)
    )

    # 8. Display top features.

    print("\n" + "=" * 110)
    print("TOP 20 NEURAL NETWORK FEATURES")
    print("=" * 110)

    print(
        results_df.head(20).to_string(
            index=False,
            formatters={
                "ROC-AUC Importance Mean": "{:.6f}".format,
                "ROC-AUC Importance Std": "{:.6f}".format,
                "Average Precision Importance Mean": "{:.6f}".format,
                "Average Precision Importance Std": "{:.6f}".format,
            }
        )
    )

    # 9. Save CSV report.

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nResults saved to:", OUTPUT_PATH)

    # 10. Experiment summary.

    print("\n========== EXPERIMENT SUMMARY ==========")

    print("Selected model:", MODEL_PATH)
    print("Validation sample size:", SAMPLE_SIZE)
    print("Features evaluated:", feature_count)
    print("Repeats per feature:", N_REPEATS)

    print(
        "Baseline ROC-AUC:",
        round(baseline_roc_auc, 4)
    )

    print(
        "Baseline Average Precision:",
        round(baseline_average_precision, 4)
    )

    print("\nPermutation feature importance completed!")

    # Release resources.

    del X_sample
    del baseline_probabilities
    del model

    keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    main()
