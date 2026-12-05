
from src.data_split import split_data
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Perform train-validation split
X_train, X_val, y_train, y_val = split_data(df)

print("========== DATA SPLIT VERIFICATION ==========")

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nValidation target distribution:")
print(y_val.value_counts(normalize=True) * 100)

print("\nTraining default rate:", round(y_train.mean() * 100, 2), "%")
print("Validation default rate:", round(y_val.mean() * 100, 2), "%")
