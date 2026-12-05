
"""
Random Forest 5-Fold Cross-Validation
Home Credit Default Risk Prediction
"""

import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_split import split_data
from src.random_forest import create_random_forest_pipeline


# Load dataset
print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")
X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))


# Create Random Forest pipeline
model = create_random_forest_pipeline(X_train)

# Limit parallel processing
model.set_params(classifier__n_jobs=2)


# Configure 5-Fold Cross-Validation
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


# Perform cross-validation
print("\nStarting Random Forest 5-Fold Cross-Validation...")

cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=skf,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False
)


# Display fold-wise results
results_df = pd.DataFrame({
    "Fold": range(1, 6),
    "Accuracy": cv_results["test_accuracy"],
    "Precision": cv_results["test_precision"],
    "Recall": cv_results["test_recall"],
    "F1 Score": cv_results["test_f1"],
    "ROC-AUC": cv_results["test_roc_auc"]
})

print("\n========== RANDOM FOREST CV RESULTS ==========")
print(results_df.to_string(index=False))


# Average results
print("\n========== AVERAGE SCORES ==========")

for metric in scoring:
    scores = cv_results[f"test_{metric}"]
    print(
        f"{metric.upper():10}: "
        f"{scores.mean():.4f} (+/- {scores.std():.4f})"
    )


# Save results
Path("reports").mkdir(exist_ok=True)

results_df.to_csv(
    "reports/random_forest_cross_validation.csv",
    index=False
)

print("\nResults saved:")
print("reports/random_forest_cross_validation.csv")
