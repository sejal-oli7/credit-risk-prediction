
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Selected categorical features
features = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE"
]

# Create reports directory if needed
import os
os.makedirs("reports", exist_ok=True)

print("\n========== CATEGORICAL VISUALIZATION ==========")

sns.set_theme(style="whitegrid")

for feature in features:

    # 1. Applicant distribution
    counts = df[feature].value_counts()

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        x=counts.values,
        y=counts.index
    )

    ax.bar_label(ax.containers[0], fmt="%.0f", padding=3)

    plt.title(f"Applicant Distribution: {feature}")
    plt.xlabel("Number of Applicants")
    plt.ylabel(feature)
    plt.tight_layout()

    filename = f"reports/{feature.lower()}_distribution.png"

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {filename}")

    # 2. Payment difficulty rate
    risk_rate = (
        df.groupby(feature)["TARGET"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        x=risk_rate.values,
        y=risk_rate.index
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f%%",
        padding=3
    )

    plt.axvline(
        df["TARGET"].mean() * 100,
        linestyle="--",
        label="Overall difficulty rate"
    )

    plt.title(f"Payment Difficulty Rate by {feature}")
    plt.xlabel("Payment Difficulty Rate (%)")
    plt.ylabel(feature)
    plt.legend()
    plt.tight_layout()

    filename = f"reports/{feature.lower()}_risk_rate.png"

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {filename}")

print("\nCategorical visualizations completed!")
