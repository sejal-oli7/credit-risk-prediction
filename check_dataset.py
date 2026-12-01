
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
