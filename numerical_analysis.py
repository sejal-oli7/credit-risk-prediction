
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Select numerical financial features
features = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY"
]

# Display descriptive statistics
print("\n========== NUMERICAL FEATURE ANALYSIS ==========")
print(df[features].describe().round(2))

# Create distribution plots
for feature in features:
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=feature,
        bins=50,
        kde=True
    )

    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")

    plt.tight_layout()

    filename = f"reports/{feature.lower()}_distribution.png"
    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")

print("\nNumerical analysis completed!")
