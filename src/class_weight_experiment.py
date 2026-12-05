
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


# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Split dataset
X_train, X_val, y_train, y_val = split_data(df)

# Create two models
models = {
    "Without Class Weight": None,
    "With Balanced Class Weight": "balanced"
}

results = []

for model_name, class_weight in models.items():

    print(f"\nTraining: {model_name}")

    # Create existing preprocessing + Logistic Regression pipeline
    pipeline = create_logistic_regression_pipeline(X_train)

    # Change only class_weight
    pipeline.set_params(
    classifier__class_weight=class_weight,
    classifier__max_iter=200,
    classifier__tol=0.01
)
    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    # Evaluation
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
        "F1 Score": f1_score(y_val, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, y_prob)
    }

    results.append(metrics)

    print(f"Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall:    {metrics['Recall']:.4f}")
    print(f"F1 Score:  {metrics['F1 Score']:.4f}")
    print(f"ROC-AUC:   {metrics['ROC-AUC']:.4f}")


# Create comparison table
results_df = pd.DataFrame(results)

print("\n========== CLASS WEIGHT COMPARISON ==========")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "reports/class_weight_comparison.csv",
    index=False
)

print("\nResults saved: reports/class_weight_comparison.csv")
