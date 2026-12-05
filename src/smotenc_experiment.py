
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.smotenc_model import train_smotenc_model


# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Split dataset
X_train, X_val, y_train, y_val = split_data(df)

print("========== SMOTENC MODEL TRAINING ==========")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Train SMOTENC model
print("\nTraining SMOTENC Logistic Regression...")

model = train_smotenc_model(X_train, y_train)

# Predictions
y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]

# Evaluation
results = {
    "Model": "SMOTENC Logistic Regression",
    "Accuracy": accuracy_score(y_val, y_pred),
    "Precision": precision_score(y_val, y_pred, zero_division=0),
    "Recall": recall_score(y_val, y_pred, zero_division=0),
    "F1 Score": f1_score(y_val, y_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_val, y_prob)
}

print("\n========== SMOTENC RESULTS ==========")

for metric, value in results.items():
    if metric == "Model":
        print(f"{metric}: {value}")
    else:
        print(f"{metric}: {value:.4f}")

# Save results
results_df = pd.DataFrame([results])
results_df.to_csv(
    "reports/smotenc_results.csv",
    index=False
)

print("\nResults saved: reports/smotenc_results.csv")
