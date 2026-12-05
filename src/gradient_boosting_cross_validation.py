
"""
Gradient Boosting Balanced
5-Fold Cross-Validation
Home Credit Default Risk Prediction
"""

import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))


# 2. Create Gradient Boosting pipeline
model = create_gradient_boosting_pipeline(X_train)

# Enable balanced class weights
model.set_params(
    classifier__class_weight="balanced"
)


# 3. Configure Stratified K-Fold
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 4. Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


# 5. Perform cross-validation
print("\nStarting Gradient Boosting Balanced 5-Fold CV...")

cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=skf,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False
)


# 6. Display fold-wise results
results_df = pd.DataFrame({
    "Fold": range(1, 6),
    "Accuracy": cv_results["test_accuracy"],
    "Precision": cv_results["test_precision"],
    "Recall": cv_results["test_recall"],
    "F1 Score": cv_results["test_f1"],
    "ROC-AUC": cv_results["test_roc_auc"]
})

print("\n========== GRADIENT BOOSTING CV RESULTS ==========")
print(results_df.to_string(index=False))


# 7. Average scores
print("\n========== AVERAGE CROSS-VALIDATION SCORES ==========")

for metric in scoring:
    scores = cv_results[f"test_{metric}"]

    print(
        f"{metric.upper():10}: "
        f"{scores.mean():.4f} (+/- {scores.std():.4f})"
    )


# 8. Save results
Path("reports").mkdir(exist_ok=True)

output_path = "reports/gradient_boosting_cross_validation.csv"

results_df.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
