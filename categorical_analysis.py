
import pandas as pd

df = pd.read_csv("data/raw/application_train.csv")

categorical_features = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE"
]

print("\n========== CATEGORICAL FEATURE ANALYSIS ==========")

for feature in categorical_features:
    print(f"\n--- {feature} ---")
    print(df[feature].value_counts(dropna=False))

print("\nCategorical analysis completed!")

