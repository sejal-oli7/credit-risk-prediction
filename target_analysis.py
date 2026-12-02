
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Calculate target counts and percentages
target_counts = df["TARGET"].value_counts().sort_index()
target_percentages = (
    df["TARGET"].value_counts(normalize=True).sort_index() * 100
)

# Display statistics
print("\n========== TARGET DISTRIBUTION ==========")

for target in target_counts.index:
    label = "No Payment Difficulties" if target == 0 else "Payment Difficulties"

    print(f"\n{label}")
    print(f"Applicants: {target_counts[target]:,}")
    print(f"Percentage: {target_percentages[target]:.2f}%")

# Calculate imbalance ratio
imbalance_ratio = target_counts[0] / target_counts[1]

print("\n========== CLASS IMBALANCE ==========")
print(f"Majority / Minority ratio: {imbalance_ratio:.2f}:1")

# Create visualization
plt.figure(figsize=(9, 6))

ax = sns.barplot(
    x=["No Difficulties (0)", "Difficulties (1)"],
    y=target_counts.values
)

# Add count and percentage labels
for i, value in enumerate(target_counts.values):
    percentage = target_percentages.iloc[i]

    ax.text(
        i,
        value + 3000,
        f"{value:,}\n({percentage:.2f}%)",
        ha="center",
        fontweight="bold"
    )

plt.title("Class Imbalance in Credit Risk Dataset")
plt.xlabel("Loan Repayment Status")
plt.ylabel("Number of Applicants")
plt.tight_layout()

plt.savefig(
    "reports/target_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nTarget analysis completed!")
