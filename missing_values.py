
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Calculate missing values
missing = df.isnull().sum()

# Calculate missing percentages
missing_percentage = (missing / len(df)) * 100

# Create summary
missing_summary = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": missing_percentage
})

# Show columns containing missing values
missing_summary = missing_summary[
    missing_summary["Missing_Count"] > 0
].sort_values(by="Missing_Percentage", ascending=False)

print("\n========== MISSING VALUE ANALYSIS ==========")
print(missing_summary.to_string())

print("\nTotal columns with missing values:", len(missing_summary))
print("Total missing cells:", missing.sum())
