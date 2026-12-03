"""
Model Comparison
Home Credit Default Risk Prediction
"""

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data

from src.model_training import train_logistic_regression
from src.decision_tree import train_decision_tree
from src.random_forest import train_random_forest


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)


models = {
    "Logistic Regression": train_logistic_regression,
    "Decision Tree": train_decision_tree,
    "Random Forest": train_random_forest
}

results = []

for model_name, train_function in models.items():

    print(f"\nTraining {model_name}...")

    model = train_function(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, probabilities)
    })


comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="ROC-AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format,
            "ROC-AUC": "{:.4f}".format
        }
    )
)


best_model = comparison.iloc[0]

print("\n========== BEST MODEL ==========")
print("Model:", best_model["Model"])
print("ROC-AUC:", round(best_model["ROC-AUC"], 4))


from pathlib import Path

Path("reports").mkdir(exist_ok=True)

comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nComparison report saved at reports/model_comparison.csv")