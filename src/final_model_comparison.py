
"""
Final Model Comparison
Home Credit Default Risk Prediction

All models use the same train-validation split
and the same evaluation metrics.
"""

from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.model_training import create_logistic_regression_pipeline
from src.decision_tree import create_decision_tree_pipeline
from src.random_forest import create_random_forest_pipeline
from src.smote_model import create_smote_pipeline
from src.smotenc_model import create_smotenc_pipeline
from src.gradient_boosting import create_gradient_boosting_pipeline


# --------------------------------------------------
# 1. Load dataset and split data
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))


# --------------------------------------------------
# 2. Define models
# --------------------------------------------------

models = {
    "Logistic Regression": create_logistic_regression_pipeline,
    "Decision Tree": create_decision_tree_pipeline,
    "Random Forest": create_random_forest_pipeline,
    "SMOTE Logistic Regression": create_smote_pipeline,
    "SMOTENC Logistic Regression": create_smotenc_pipeline,
    "Gradient Boosting": create_gradient_boosting_pipeline,
    "Gradient Boosting Balanced": create_gradient_boosting_pipeline
}


# --------------------------------------------------
# 3. Train and evaluate models
# --------------------------------------------------

results = []

for model_name, model_function in models.items():

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    model = model_function(X_train)

    # Use comparable Logistic Regression iteration settings
    if model_name in [
        "Logistic Regression",
        "SMOTE Logistic Regression",
        "SMOTENC Logistic Regression"
    ]:
        model.set_params(
            classifier__max_iter=200,
            classifier__tol=0.01
        )

    # Limit Random Forest parallel jobs
    if model_name == "Random Forest":
        model.set_params(classifier__n_jobs=2)

    # Compare Gradient Boosting class-weight settings
    if model_name == "Gradient Boosting":
        model.set_params(classifier__class_weight=None)

    elif model_name == "Gradient Boosting Balanced":
        model.set_params(classifier__class_weight="balanced")

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    # Calculate evaluation metrics
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, y_prob)
    }

    results.append(metrics)

    print(f"Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall:    {metrics['Recall']:.4f}")
    print(f"F1 Score:  {metrics['F1 Score']:.4f}")
    print(f"ROC-AUC:   {metrics['ROC-AUC']:.4f}")


# --------------------------------------------------
# 4. Compare all models
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
).reset_index(drop=True)

print("\n\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)

output_path = "reports/final_model_comparison.csv"

results_df.to_csv(output_path, index=False)

print("\nFinal comparison saved to:", output_path)

print("\nFinal model comparison completed!")
