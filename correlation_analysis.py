
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Select important numerical features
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

print("\n========== CORRELATION WITH TARGET ==========")
print(
    correlation["TARGET"]
    .sort_values()
    .round(3)
)

# Plot heatmap
plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Numerical Features")
plt.tight_layout()

plt.savefig(
    "reports/correlation_heatmap.png",
    dpi=300
)

plt.close()

print("\nCorrelation heatmap saved successfully!")
