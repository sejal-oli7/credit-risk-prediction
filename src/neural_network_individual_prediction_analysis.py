
"""
Individual Neural Network Prediction Analysis
Home Credit Default Risk Prediction

Analyzes individual validation-set predictions.
The independent test set is not used for analysis.
"""

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split

from src.feature_engineering import create_features
from src.neural_network_preprocessing import (
    prepare_neural_network_data
)


MODEL_PATH = "models/neural_network_regularized_l2.keras"

OUTPUT_PATH = (
    "reports/neural_network_individual_predictions.csv"
)

SELECTED_THRESHOLD = 0.654183


def categorize_probability(probability):

    if probability < 0.30:
        return "Low"

    elif probability < SELECTED_THRESHOLD:
        return "Medium"

    return "High"


def get_validation_applicant_ids():

    print("\nLoading applicant identifiers...")

    df = pd.read_csv(
        "data/raw/application_train.csv"
    )

    df = create_features(df)

    # Reproduce the exact split used by split_three_way.
    X = df.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore"
    )

    y = df["TARGET"]

    indices = np.arange(len(df))

    development_indices, _ = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    _, validation_indices = train_test_split(
        development_indices,
        test_size=0.20,
        random_state=43,
        stratify=y.iloc[development_indices]
    )

    applicant_ids = (
        df.iloc[validation_indices]["SK_ID_CURR"]
        .reset_index(drop=True)
    )

    return applicant_ids


def analyze_individual_predictions():

    print("=" * 75)
    print("INDIVIDUAL NEURAL NETWORK PREDICTION ANALYSIS")
    print("=" * 75)

    # Prepare data using the existing preprocessing pipeline.
    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_neural_network_data()

    # Release unused matrices to reduce memory usage.
    del X_train, X_test, y_train, y_test, preprocessor

    print("\nLoading selected neural network...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Model loaded successfully.")

    print("\nGenerating validation predictions...")

    probabilities = model.predict(
        X_val,
        batch_size=512,
        verbose=1
    ).ravel()

    predicted_classes = (
        probabilities >= SELECTED_THRESHOLD
    ).astype(int)

    actual_classes = y_val.to_numpy()

    print("\nRecovering validation applicant IDs...")

    applicant_ids = get_validation_applicant_ids()

    # Verify that all arrays are aligned.
    assert len(applicant_ids) == len(probabilities)
    assert len(actual_classes) == len(probabilities)

    # Create individual prediction report.
    results = pd.DataFrame({

        "Applicant_ID": applicant_ids,

        "Actual_Default": actual_classes,

        "Predicted_Probability": probabilities,

        "Predicted_Class": predicted_classes,

        "Prediction_Category": [
            categorize_probability(p)
            for p in probabilities
        ],

        "Prediction_Result": np.where(
            predicted_classes == actual_classes,
            "Correct",
            "Incorrect"
        )
    })

    results["Predicted_Probability"] = (
        results["Predicted_Probability"].round(6)
    )

    # Highest predicted risk first.
    results = results.sort_values(
        by="Predicted_Probability",
        ascending=False
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== ANALYSIS SUMMARY ==========")

    print("Validation applicants:", len(results))

    print("Selected threshold:", SELECTED_THRESHOLD)

    print("\nPrediction categories:")

    print(
        results["Prediction_Category"]
        .value_counts()
    )

    print("\nPrediction results:")

    print(
        results["Prediction_Result"]
        .value_counts()
    )

    print("\nHighest-risk predictions:")

    print(
        results.head(10).to_string(index=False)
    )

    print("\nLowest-risk predictions:")

    print(
        results.tail(10)
        .sort_values(
            by="Predicted_Probability"
        )
        .to_string(index=False)
    )

    print("\nOutput saved:", OUTPUT_PATH)

    print("\nIndividual prediction analysis completed!")


if __name__ == "__main__":

    analyze_individual_predictions()
