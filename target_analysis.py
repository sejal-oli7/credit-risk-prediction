
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Calculate target counts
target_counts = df["TARGET"].value_counts().sort_index()

# Display target distribution
print("Target distribution:")
print(target_counts)

print("\nTarget percentages:")
print((df["TARGET"].value_counts(normalize=True) * 100).round(2))

# Create visualization
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="TARGET"
)

plt.title("Loan Repayment Difficulty Distribution")
plt.xlabel("Target (0 = No Difficulty, 1 = Difficulty)")
plt.ylabel("Number of Applicants")
plt.xticks([0, 1], ["No Difficulty (0)", "Difficulty (1)"])

plt.tight_layout()
plt.savefig("reports/target_distribution.png", dpi=300)
plt.close()
