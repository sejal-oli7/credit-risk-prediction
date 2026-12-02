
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

print("\n========== NUMERICAL FEATURE ANALYSIS ==========")

# 1. Descriptive statistics
print("\n--- Descriptive Statistics ---")
print(df[features].describe().round(2))

# 2. Skewness analysis
print("\n--- Skewness Analysis ---")

skewness = df[features].skew()

print(skewness.round(2))

# 3. Outlier detection using IQR
print("\n--- Outlier Analysis (IQR Method) ---")

outlier_results = []

for feature in features:

    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[feature] < lower_bound) |
        (df[feature] > upper_bound)
    ]

    outlier_results.append({
        "Feature": feature,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": len(outliers),
        "Outlier_Percentage": (
            len(outliers) / len(df)
        ) * 100
    })

outlier_df = pd.DataFrame(outlier_results)

print(outlier_df.round(2).to_string(index=False))

# 4. Distribution plots
for feature in features:

    plt.figure(figsize=(9, 5))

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

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")

# 5. Boxplots for outlier visualization
for feature in features:

    plt.figure(figsize=(9, 4))

    sns.boxplot(data=df, x=feature)

    plt.title(f"Outlier Analysis: {feature}")
    plt.xlabel(feature)

    plt.tight_layout()

    filename = f"reports/{feature.lower()}_boxplot.png"

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")

print("\nNumerical analysis completed!")
