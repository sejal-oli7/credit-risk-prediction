
"""
Applicant-Level Risk Prediction Across Random Seeds
Home Credit Default Risk Prediction

Retrains the selected L2-regularized neural network using
multiple random seeds and saves validation probabilities
for every applicant.

Purpose:
Enable applicant-level risk ranking stability analysis.

Data policy:
- Reproduces the original 64/16/20 split.
- Fits preprocessing on training data only.
- Uses validation data for model selection and predictions.
- Never accesses the independent test set.
"""

from pathlib import Path
import gc

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.feature_engineering import create_features
from src.neural_network_preprocessing import (
    create_neural_network_preprocessor,
)
from src.neural_network_regularization import (
    build_regularized_model,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/raw/application_train.csv")

OUTPUT_PATH = Path(
    "reports/neural_network_applicant_seed_predictions.csv"
)

SEEDS = [42, 21, 100, 2026, 7]

L2_STRENGTH = 0.001
DROPOUT_RATE = 0.0

EPOCHS = 20
BATCH_SIZE = 512
PATIENCE = 3

# Same settings as the existing model seed experiment.
LEARNING_RATE = 0.001


# ============================================================
# TRAINING AND VALIDATION DATA
# ============================================================

def prepare_training_validation_data():
    """
    Reproduce the original stratified 64/16/20 split.

    The independent test indices are discarded immediately.
    No test features or labels are accessed.
    """

    print("\nLoading original dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Original dataset shape:", df.shape)

    print("\nApplying feature engineering...")

    df = create_features(df)

    y = df["TARGET"]
    indices = np.arange(len(df))

    # First split: 80% development, 20% independent test.
    development_indices, _, development_y, _ = (
        train_test_split(
            indices,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
    )

    # Second split: 80% training, 20% validation
    # from the development portion.
    train_indices, val_indices, _, _ = (
        train_test_split(
            development_indices,
            development_y,
            test_size=0.20,
            random_state=43,
            stratify=development_y,
        )
    )

    print("\nTraining applicants:", len(train_indices))
    print("Validation applicants:", len(val_indices))

    # Access only training and validation records.
    train_df = df.iloc[train_indices]
    val_df = df.iloc[val_indices]

    X_train = train_df.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore",
    )

    X_val = val_df.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore",
    )

    y_train = train_df["TARGET"].to_numpy(
        dtype=np.int32
    )

    y_val = val_df["TARGET"].to_numpy(
        dtype=np.int32
    )

    # Retain validation applicant identifiers and labels.
    validation_metadata = pd.DataFrame({
        "Applicant_ID": val_df["SK_ID_CURR"].to_numpy(),
        "Actual_Default": y_val,
    })

    # Replace infinite values before preprocessing.
    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X_val = X_val.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    print("\nFitting preprocessor on training data only...")

    preprocessor = create_neural_network_preprocessor(
        X_train
    )

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_val_processed = preprocessor.transform(
        X_val
    )

    # Convert to dense float32 arrays.
    print("\nConverting matrices to dense float32...")

    X_train_processed = X_train_processed.toarray().astype(
        np.float32,
        copy=False,
    )

    X_val_processed = X_val_processed.toarray().astype(
        np.float32,
        copy=False,
    )

    print("\nTraining shape:", X_train_processed.shape)
    print("Validation shape:", X_val_processed.shape)

    print(
        "Training class distribution:",
        np.bincount(y_train),
    )

    print(
        "Validation class distribution:",
        np.bincount(y_val),
    )

    return (
        X_train_processed,
        X_val_processed,
        y_train,
        y_val,
        validation_metadata,
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(y_train):
    """Calculate balanced class weights from training labels."""

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    return {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }


# ============================================================
# TRAIN MODEL AND GENERATE VALIDATION PREDICTIONS
# ============================================================

def train_seed_model(
    seed,
    X_train,
    X_val,
    y_train,
    y_val,
    class_weights,
):
    """Train one model and return applicant-level probabilities."""

    print("\n" + "=" * 75)
    print(f"TRAINING RANDOM SEED: {seed}")
    print("=" * 75)

    keras.backend.clear_session()
    gc.collect()

    # Reproducible initialization and training randomness.
    tf.keras.utils.set_random_seed(seed)

    model = build_regularized_model(
        input_features=X_train.shape[1],
        dropout_rate=DROPOUT_RATE,
        l2_strength=L2_STRENGTH,
    )

    # Keep the optimizer configuration explicit.
    model.optimizer.learning_rate.assign(
        LEARNING_RATE
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=2,
        shuffle=True,
    )

    best_epoch = (
        int(np.argmax(history.history["val_auc"])) + 1
    )

    print("\nGenerating validation probabilities...")

    probabilities = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0,
    ).ravel()

    if len(probabilities) != len(y_val):
        raise ValueError(
            f"Seed {seed}: prediction count mismatch."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Seed {seed}: non-finite probabilities."
        )

    if not np.all(
        (probabilities >= 0) & (probabilities <= 1)
    ):
        raise ValueError(
            f"Seed {seed}: probabilities outside [0, 1]."
        )

    print("Seed:", seed)
    print("Best epoch:", best_epoch)
    print("Mean probability:", probabilities.mean())
    print("Probability standard deviation:", probabilities.std())

    del model
    del history

    gc.collect()
    keras.backend.clear_session()

    return probabilities, best_epoch


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("APPLICANT-LEVEL RISK PREDICTION ACROSS RANDOM SEEDS")
    print("=" * 75)

    print("Random seeds:", SEEDS)
    print("L2 strength:", L2_STRENGTH)
    print("Dropout rate:", DROPOUT_RATE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    (
        X_train,
        X_val,
        y_train,
        y_val,
        validation_metadata,
    ) = prepare_training_validation_data()

    class_weights = calculate_class_weights(
        y_train
    )

    print("\nTraining class weights:")
    print(class_weights)

    # Start with applicant identifiers and actual labels.
    predictions = validation_metadata.copy()

    best_epochs = []

    # Train one model per random seed.
    for seed in SEEDS:

        probabilities, best_epoch = train_seed_model(
            seed=seed,
            X_train=X_train,
            X_val=X_val,
            y_train=y_train,
            y_val=y_val,
            class_weights=class_weights,
        )

        column_name = f"Probability_Seed_{seed}"

        predictions[column_name] = probabilities

        best_epochs.append({
            "Seed": seed,
            "Best_Epoch": best_epoch,
        })

    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    expected_columns = (
        2 + len(SEEDS)
    )

    if predictions.shape != (
        len(validation_metadata),
        expected_columns,
    ):
        raise ValueError(
            "Unexpected applicant prediction shape."
        )

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate validation applicant IDs."
        )

    if predictions.isna().any().any():
        raise ValueError(
            "Missing values detected in prediction output."
        )

    if not np.array_equal(
        predictions["Actual_Default"].to_numpy(),
        y_val,
    ):
        raise ValueError(
            "Validation target mismatch."
        )

    for seed in SEEDS:

        column = f"Probability_Seed_{seed}"

        if not np.isfinite(predictions[column]).all():
            raise ValueError(
                f"Non-finite predictions for seed {seed}."
            )

        if not predictions[column].between(0, 1).all():
            raise ValueError(
                f"Invalid probabilities for seed {seed}."
            )

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # VERIFY SAVED FILE
    # --------------------------------------------------------

    saved = pd.read_csv(OUTPUT_PATH)

    if saved.shape != predictions.shape:
        raise ValueError(
            "Saved output shape mismatch."
        )

    if saved["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate IDs in saved output."
        )

    if saved.isna().any().any():
        raise ValueError(
            "Missing values in saved output."
        )

    print("\n" + "=" * 75)
    print("APPLICANT-LEVEL PREDICTION SUMMARY")
    print("=" * 75)

    print("Output file:", OUTPUT_PATH)
    print("Output shape:", saved.shape)
    print("Validation applicants:", len(saved))
    print("Number of seeds:", len(SEEDS))

    print("\nBest epochs:")
    print(pd.DataFrame(best_epochs).to_string(index=False))

    print("\nProbability summary:")

    probability_columns = [
        f"Probability_Seed_{seed}"
        for seed in SEEDS
    ]

    print(
        saved[probability_columns].describe().round(6)
    )

    print("\nDuplicate applicants:", saved["Applicant_ID"].duplicated().sum())
    print("Missing values:", saved.isna().sum().sum())

    print("\nIndependent test set: NOT USED.")
    print("Applicant-level seed predictions completed.")


if __name__ == "__main__":
    main()
