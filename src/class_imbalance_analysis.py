
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Calculate class counts
class_counts = df["TARGET"].value_counts().sort_index()

# Display class distribution
print("========== CLASS IMBALANCE ANALYSIS ==========")
print(class_counts)

print("\nClass percentages:")
print(df["TARGET"].value_counts(normalize=True).sort_index() * 100)

# Plot class distribution
plt.figure(figsize=(8, 5))

class_counts.plot(
    kind="bar",
    color=["steelblue", "tomato"]
)

plt.title("Credit Default Class Distribution")
plt.xlabel("TARGET (0 = No Default, 1 = Default)")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()

# Save chart
plt.savefig("reports/class_imbalance_distribution.png")

print("\nChart saved: reports/class_imbalance_distribution.png")

