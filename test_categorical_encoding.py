
import pandas as pd

from sklearn.model_selection import train_test_split

from src.missing_value_preprocessing import preprocess_missing_values
from src.categorical_encoding import encode_categorical_features

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")

# Separate features and target
X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Handle missing values first
X_train, X_test, imputer = preprocess_missing_values(
    X_train,
    X_test
)

# Encode categorical features
X_train_encoded, X_test_encoded, encoder = (
    encode_categorical_features(X_train, X_test)
)

print("========== ENCODING RESULTS ==========")

print("Training shape:", X_train_encoded.shape)
print("Testing shape:", X_test_encoded.shape)

print("Training matrix type:", type(X_train_encoded))
print("Testing matrix type:", type(X_test_encoded))

print("\nNumber of encoded features:")
print(X_train_encoded.shape[1])

print("\nEncoding completed successfully!")
