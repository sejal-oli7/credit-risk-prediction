
import pandas as pd

from src.data_split import split_data


# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Split dataset
X_train, X_val, y_train, y_val = split_data(df)

print("========== TRAIN-VALIDATION SPLIT ==========")

print("Original dataset:", df.shape)
print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nValidation target distribution:")
print(y_val.value_counts(normalize=True) * 100)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nData splitting completed successfully!")
