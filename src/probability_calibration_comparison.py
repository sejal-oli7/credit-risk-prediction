
"""
Probability Calibration Comparison
Home Credit Default Risk Prediction

Compares:
1. Original Gradient Boosting
2. Sigmoid calibration
3. Isotonic calibration

Calibration is fitted using training data only.
Evaluation uses validation data only.
"""

import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score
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

    print("\nCreating original Gradient Boosting model...")

    base_model = create_gradient_boosting_pipeline(X_train)
    base_model.set_params(classifier__class_weight="balanced")

    print("\nTraining original model...")
    base_model.fit(X_train, y_train)

    print("\nTraining sigmoid calibrated model...")

    sigmoid_model = CalibratedClassifierCV(
        estimator=create_gradient_boosting_pipeline(X_train).set_params(
            classifier__class_weight="balanced"
        ),
        method="sigmoid",
        cv=3,
        n_jobs=1
    )

    sigmoid_model.fit(X_train, y_train)

    print("\nTraining isotonic calibrated model...")

    isotonic_model = CalibratedClassifierCV(
        estimator=create_gradient_boosting_pipeline(X_train).set_params(
            classifier__class_weight="balanced"
        ),
        method="isotonic",
        cv=3,
        n_jobs=1
    )

    isotonic_model.fit(X_train, y_train)

    print("\nGenerating validation probabilities...")

    models = {
        "Original": base_model,
        "Sigmoid": sigmoid_model,
        "Isotonic": isotonic_model
    }

    results = []

    for name, model in models.items():

        probabilities = model.predict_proba(X_val)[:, 1]

        results.append({
            "Model": name,
            "Brier_Score": brier_score_loss(
                y_val, probabilities
            ),
            "ROC_AUC": roc_auc_score(
                y_val, probabilities
            )
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/probability_calibration_comparison.csv",
        index=False
    )

    print("\n========== CALIBRATION COMPARISON ==========")
    print(results_df.round(6).to_string(index=False))

    best_model = results_df.loc[
        results_df["Brier_Score"].idxmin()
    ]

    print("\n========== BEST CALIBRATION METHOD ==========")
    print(f"Method: {best_model['Model']}")
    print(f"Brier Score: {best_model['Brier_Score']:.6f}")
    print(f"ROC-AUC: {best_model['ROC_AUC']:.6f}")

    print(
        "\nReport saved to "
        "reports/probability_calibration_comparison.csv"
    )

    print(
        "\nNote: Calibration models were fitted using training data only. "
        "Validation data was used for comparison. "
        "The independent test set was not used."
    )


if __name__ == "__main__":
    main()
