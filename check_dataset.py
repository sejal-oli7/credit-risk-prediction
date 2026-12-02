
import pandas as pd

# Load the dataset
DATA_PATH = "data/raw/application_train.csv"

df = pd.read_csv(DATA_PATH)

# Dataset overview
print("\n========== DATASET OVERVIEW ==========")
print("Dataset shape:", df.shape)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== TARGET DISTRIBUTION ==========")
print(df["TARGET"].value_counts())

print("\n========== TARGET PERCENTAGES ==========")
print(
    (df["TARGET"].value_counts(normalize=True) * 100).round(2)
)

# 9. Missing values analysis

print("\n========== MISSING VALUES ANALYSIS ==========")

missing_values = df.isnull().sum()

missing_percentage = (missing_values / len(df)) * 100

missing_df = pd.DataFrame({
    "Missing_Values": missing_values,
    "Missing_Percentage": missing_percentage
})

missing_df = missing_df[
    missing_df["Missing_Values"] > 0
].sort_values(
    by="Missing_Percentage",
    ascending=False
)

print(missing_df.head(30).round(2))

print("\nTotal columns with missing values:",
      len(missing_df))

