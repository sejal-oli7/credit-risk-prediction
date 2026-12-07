"""
Model Stability Analysis
Home Credit Default Risk Prediction

Compares Gradient Boosting performance across
different stratified train-validation splits.
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

from src.feature_engineering import create_features
from src.gradient_boosting import create_gradient_boosting_pipeline


def main():

    print("Loading dataset...")
    df = pd.read_csv("data/raw/application_train.csv")

    print("\nApplying feature engineering...")
    df = create_features(df)

    # Remove target and applicant ID
    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = df["TARGET"]

    seeds = [21, 42, 100]

    results = []

    for seed in seeds:

        print(f"\nRunning experiment with random seed: {seed}")

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y,
            random_state=seed
        )

        model = create_gradient_boosting_pipeline(X_train)

        model.set_params(
            classifier__class_weight="balanced"
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]

        predictions = (probabilities >= 0.50).astype(int)

        auc = roc_auc_score(y_val, probabilities)

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        results.append({
            "Random_Seed": seed,
            "Training_Samples": len(X_train),
            "Validation_Samples": len(X_val),
            "ROC_AUC": auc,
            "F1_Score": f1
        })

        print(f"ROC-AUC: {auc:.4f}")
        print(f"F1 Score: {f1:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/model_stability_analysis.csv",
        index=False
    )

    print("\n========== MODEL STABILITY RESULTS ==========")

    print(results_df.round(4).to_string(index=False))

    print("\n========== STABILITY SUMMARY ==========")

    print(
        f"Mean ROC-AUC: {results_df['ROC_AUC'].mean():.4f}"
    )

    print(
        f"ROC-AUC Standard Deviation: "
        f"{results_df['ROC_AUC'].std():.4f}"
    )

    print(
        f"Mean F1 Score: {results_df['F1_Score'].mean():.4f}"
    )

    print(
        f"F1 Standard Deviation: "
        f"{results_df['F1_Score'].std():.4f}"
    )

    print(
        "\nReport saved to "
        "reports/model_stability_analysis.csv"
    )

    print(
        "\nNote: This is a repeated holdout stability experiment, "
        "not independent external validation. "
        "Each split is stratified. "
        "The independent test set is not used."
    )


if __name__ == "__main__":
    main()