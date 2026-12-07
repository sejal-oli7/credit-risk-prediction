
"""
Validation Probability Calibration
Home Credit Default Risk Prediction

Evaluates probability calibration using validation data only.
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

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
    model.set_params(classifier__class_weight="balanced")
    model.fit(X_train, y_train)

    print("\nGenerating validation probabilities...")

    probabilities = model.predict_proba(X_val)[:, 1]

    brier = brier_score_loss(y_val, probabilities)

    fraction_positive, mean_predicted = calibration_curve(
        y_val,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    calibration_df = pd.DataFrame({
        "Mean_Predicted_Probability": mean_predicted,
        "Observed_Default_Rate": fraction_positive
    })

    calibration_df.to_csv(
        "reports/validation_probability_calibration.csv",
        index=False
    )

    print("\n========== PROBABILITY CALIBRATION ==========")
    print(f"Brier Score: {brier:.6f}")

    print("\nCalibration Table:")
    print(calibration_df.round(4).to_string(index=False))

    plt.figure(figsize=(8, 6))

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label="Gradient Boosting"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Default Rate")
    plt.title("Validation Probability Calibration")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "reports/validation_probability_calibration.png",
        dpi=300
    )

    plt.close()

    print("\nReports saved:")
    print("- reports/validation_probability_calibration.csv")
    print("- reports/validation_probability_calibration.png")

    print(
        "\nNote: Calibration is evaluated on validation data only. "
        "The independent test set is not used."
    )


if __name__ == "__main__":
    main()
