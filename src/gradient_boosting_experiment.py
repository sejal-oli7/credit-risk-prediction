
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Split dataset
X_train, X_val, y_train, y_val = split_data(df)

# Compare two configurations
configurations = {
    "Without Class Weight": None,
    "With Balanced Class Weight": "balanced"
}

results = []

for model_name, class_weight in configurations.items():

    print(f"\nTraining: {model_name}")

    pipeline = create_gradient_boosting_pipeline(X_train)

    pipeline.set_params(
        classifier__class_weight=class_weight
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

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

    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

# Display comparison
results_df = pd.DataFrame(results)

print("\n========== GRADIENT BOOSTING COMPARISON ==========")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "reports/gradient_boosting_experiment.csv",
    index=False
)

print("\nResults saved: reports/gradient_boosting_experiment.csv")
