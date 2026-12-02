import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Selected categorical features
categorical_features = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE"
]

print("\n========== CATEGORICAL FEATURE ANALYSIS ==========")

analysis_results = []

for feature in categorical_features:

    print(f"\n--- {feature} ---")

    # Category counts
    counts = df[feature].value_counts(dropna=False)

    # Category percentages
    percentages = df[feature].value_counts(
        dropna=False,
        normalize=True
    ) * 100

    # Payment difficulty rate
    risk_rates = df.groupby(
        feature,
        dropna=False
    )["TARGET"].mean() * 100

    for category in counts.index:

        count = counts[category]
        percentage = percentages[category]
        risk_rate = risk_rates[category]

        is_rare = percentage < 1

        print(f"\nCategory: {category}")
        print(f"Applicants: {count:,}")
        print(f"Percentage: {percentage:.2f}%")
        print(f"Payment Difficulty Rate: {risk_rate:.2f}%")

        if is_rare:
            print("Warning: Rare category (<1%)")

        analysis_results.append({
            "Feature": feature,
            "Category": str(category),
            "Applicant_Count": count,
            "Percentage": percentage,
            "Payment_Difficulty_Rate": risk_rate,
            "Is_Rare": is_rare
        })

# Save results
results_df = pd.DataFrame(analysis_results)

results_df.to_csv(
    "reports/categorical_analysis.csv",
    index=False
)

print("\nAnalysis saved to reports/categorical_analysis.csv")
print("\nCategorical analysis completed!")