
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/raw/application_train.csv")

features = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE"
]

for feature in features:

    plt.figure(figsize=(10, 5))

    order = df[feature].value_counts().index

    sns.countplot(
        data=df,
        y=feature,
        order=order
    )

    plt.title(f"Distribution of {feature}")
    plt.xlabel("Number of Applicants")
    plt.ylabel(feature)

    plt.tight_layout()

    filename = f"reports/{feature.lower()}_distribution.png"

    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")

print("\nCategorical visualizations completed!")
