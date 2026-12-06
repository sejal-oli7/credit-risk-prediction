
"""
Model Probability Calibration Analysis
Home Credit Default Risk Prediction
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


def run_calibration_analysis():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    X_train, X_val, y_train, y_val = split_data(df)

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)

    model.set_params(classifier__class_weight="balanced")

    model.fit(X_train, y_train)

    print("\nGenerating validation probabilities...")

    probabilities = model.predict_proba(X_val)[:, 1]

    brier_score = brier_score_loss(
        y_val,
        probabilities
    )

    fraction_positive, mean_predicted = calibration_curve(
        y_val,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    results = pd.DataFrame({
        "Mean_Predicted_Probability": mean_predicted,
        "Fraction_of_Actual_Defaults": fraction_positive
    })

    Path("reports").mkdir(exist_ok=True)

    results.to_csv(
        "reports/model_calibration.csv",
        index=False
    )

    print("\n========== CALIBRATION RESULTS ==========")

    print(f"Brier Score: {brier_score:.6f}")

    print("\nCalibration Data:")
    print(results.to_string(index=False))

    print("\nGenerating calibration visualization...")

    plt.figure(figsize=(9, 7))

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
    plt.ylabel("Fraction of Actual Defaults")

    plt.title("Gradient Boosting Probability Calibration")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "reports/model_calibration.png",
        dpi=300
    )

    plt.close()

    print("\nCalibration analysis saved successfully.")


if __name__ == "__main__":
    run_calibration_analysis()
