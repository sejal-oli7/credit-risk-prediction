
import pandas as pd

from sklearn.model_selection import train_test_split

from src.missing_value_preprocessing import (
    preprocess_missing_values
)

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Separate features and target
X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

# Split before fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Apply missing-value preprocessing
X_train_processed, X_test_processed, preprocessor = (
    preprocess_missing_values(X_train, X_test)
)

print("========== PREPROCESSING RESULTS ==========")

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("Original testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nRemaining missing values in training:")
print(X_train_processed.isnull().sum().sum())

print("\nRemaining missing values in testing:")
print(X_test_processed.isnull().sum().sum())

print("\nTarget distribution in training:")
print(y_train.value_counts(normalize=True))

print("\nPreprocessing completed successfully!")
