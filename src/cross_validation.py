
"""
Stratified K-Fold Cross-Validation
Home Credit Default Risk Prediction
"""

import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_split import split_data
from src.model_training import create_logistic_regression_pipeline


# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# 2. Create Logistic Regression pipeline
model = create_logistic_regression_pipeline(X_train)

# Reduce iterations to make cross-validation manageable
model.set_params(
    classifier__max_iter=200,
    classifier__tol=0.01
)


# 3. Configure Stratified K-Fold
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 4. Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


# 5. Perform cross-validation on training data only
print("\nStarting 5-Fold Cross-Validation...")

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

print("\n========== FOLD-WISE RESULTS ==========")
print(results_df.to_string(index=False))


# 7. Calculate average scores
print("\n========== AVERAGE CROSS-VALIDATION SCORES ==========")

for metric in scoring:
    scores = cv_results[f"test_{metric}"]

    print(
        f"{metric.upper():10}: "
        f"{scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )


# 8. Save results
results_df.to_csv(
    "reports/logistic_regression_cross_validation.csv",
    index=False
)

print("\nResults saved:")
print("reports/logistic_regression_cross_validation.csv")
