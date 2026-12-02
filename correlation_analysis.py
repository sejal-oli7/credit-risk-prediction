
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

os.makedirs("reports", exist_ok=True)

# Select numerical features
features = [
    "TARGET",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3"
]

# Calculate correlation matrix
correlation = df[features].corr()

# Correlation with TARGET
target_corr = (
    correlation["TARGET"]
    .drop("TARGET")
    .sort_values()
)

print("\n========== CORRELATION ANALYSIS ==========")

print("\n--- Negative Correlations ---")
print(target_corr[target_corr < 0].round(3))

print("\n--- Positive Correlations ---")
print(target_corr[target_corr > 0].round(3))

print("\n--- Strongest Correlations (Absolute) ---")
print(
    target_corr.reindex(
        target_corr.abs().sort_values(ascending=False).index
    ).head(10).round(3)
)

# Save correlation results
target_corr.to_csv(
    "reports/target_correlations.csv",
    header=["Correlation"]
)

correlation.to_csv(
    "reports/correlation_matrix.csv"
)

# Create improved heatmap
plt.figure(figsize=(13, 10))

mask = pd.DataFrame(
    False,
    index=correlation.index,
    columns=correlation.columns
)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f",
    linewidths=0.5,
    square=True,
    mask=mask
)

plt.title("Correlation Heatmap of Important Numerical Features")
plt.tight_layout()

plt.savefig(
    "reports/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved: reports/target_correlations.csv")
print("Saved: reports/correlation_matrix.csv")
print("Saved: reports/correlation_heatmap.png")

print("\nCorrelation analysis completed!")
