
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.random_forest import create_random_forest_pipeline


# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Train-validation split
X_train, X_val, y_train, y_val = split_data(df)

# Hyperparameter configurations
configurations = [
    {
        "n_estimators": 50,
        "max_depth": 8,
        "min_samples_leaf": 100
    },
    {
        "n_estimators": 50,
        "max_depth": 12,
        "min_samples_leaf": 50
    },
    {
        "n_estimators": 100,
        "max_depth": 12,
        "min_samples_leaf": 50
    }
]

results = []

for index, params in enumerate(configurations, start=1):

    print(f"\nTraining Configuration {index}: {params}")

    pipeline = create_random_forest_pipeline(X_train)

    pipeline.set_params(
        classifier__n_estimators=params["n_estimators"],
        classifier__max_depth=params["max_depth"],
        classifier__min_samples_leaf=params["min_samples_leaf"],
        classifier__min_samples_split=100,
        classifier__n_jobs=2
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "Configuration": index,
        **params,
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

    print("Accuracy:", round(metrics["Accuracy"], 4))
    print("Precision:", round(metrics["Precision"], 4))
    print("Recall:", round(metrics["Recall"], 4))
    print("F1 Score:", round(metrics["F1 Score"], 4))
    print("ROC-AUC:", round(metrics["ROC-AUC"], 4))


results_df = pd.DataFrame(results)

print("\n========== RANDOM FOREST TUNING RESULTS ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/random_forest_tuning.csv",
    index=False
)

print("\nResults saved: reports/random_forest_tuning.csv")
