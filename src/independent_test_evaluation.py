
"""
Independent Test Evaluation
Home Credit Default Risk Prediction

Trains a balanced Gradient Boosting model on the training set
and evaluates it once on the independent test set.
"""

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import create_gradient_boosting_pipeline


def main():

    print("Loading dataset...")
    df = pd.read_csv("data/raw/application_train.csv")

    print("\nApplying feature engineering...")
    df = create_features(df)

    print("\nCreating three-way split...")

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_three_way(df)

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)

    model.set_params(
        classifier__class_weight="balanced"
    )

    model.fit(X_train, y_train)

    print("\nPredicting independent test set...")

    y_probability = model.predict_proba(X_test)[:, 1]

    threshold = 0.50
    y_prediction = (y_probability >= threshold).astype(int)

    print("\n========== INDEPENDENT TEST RESULTS ==========")

    metrics = {
        "Accuracy": accuracy_score(y_test, y_prediction),
        "Precision": precision_score(
            y_test, y_prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_prediction, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_prediction, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_probability)
    }

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n========== CONFUSION MATRIX ==========")
    print(confusion_matrix(y_test, y_prediction))

    print("\n========== CLASSIFICATION REPORT ==========")
    print(
        classification_report(
            y_test,
            y_prediction,
            target_names=["Non-Default (0)", "Default (1)"],
            zero_division=0
        )
    )

    print("\nIndependent test evaluation completed!")


if __name__ == "__main__":
    main()
