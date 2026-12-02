
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Calculate missing percentages
missing_percentage = (
    df.isnull().mean() * 100
).sort_values(ascending=False)

# Keep only columns with missing values
missing_percentage = missing_percentage[
    missing_percentage > 0
]

# Select top 30 columns
top_missing = missing_percentage.head(30)

# Plot
plt.figure(figsize=(12, 8))

sns.barplot(
    x=top_missing.values,
    y=top_missing.index
)

plt.title("Top 30 Features with Missing Values")
plt.xlabel("Missing Values (%)")
plt.ylabel("Features")
plt.tight_layout()

# Save visualization
plt.savefig(
    "missing_values.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
