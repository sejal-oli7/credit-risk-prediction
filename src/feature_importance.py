
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_split import split_data
from src.random_forest import train_random_forest


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

print("Splitting dataset...")

X_train, X_val, y_train, y_val = split_data(df)

print("Training Random Forest model...")

model = train_random_forest(X_train, y_train)

print("Extracting feature importance...")

# Get preprocessing and classifier steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get feature names after preprocessing and OneHotEncoding
feature_names = preprocessor.get_feature_names_out()

# Get importance scores
importance_scores = classifier.feature_importances_

# Create feature importance DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_scores
})

# Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\n========== TOP 20 IMPORTANT FEATURES ==========")

print(
    importance_df.head(20).to_string(index=False)
)

# Save complete feature importance results
Path("reports").mkdir(exist_ok=True)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print("\nComplete feature importance saved to reports/feature_importance.csv")

# Visualize top 20 features
top_features = importance_df.head(20).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 20 Important Features - Random Forest")

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

print("Feature importance graph saved to reports/feature_importance.png")
