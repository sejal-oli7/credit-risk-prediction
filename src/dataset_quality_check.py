
"""
Dataset Quality Validation
Home Credit Default Risk Prediction
"""

import pandas as pd


def validate_dataset():
    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n========== DUPLICATE ANALYSIS ==========")
    duplicate_rows = df.duplicated().sum()
    duplicate_columns = df.columns.duplicated().sum()

    print(f"Duplicate rows: {duplicate_rows}")
    print(f"Duplicate columns: {duplicate_columns}")

    print("\n========== MISSING VALUE ANALYSIS ==========")
    total_missing = df.isnull().sum().sum()
    missing_percentage = (total_missing / df.size) * 100

    print(f"Total missing cells: {total_missing:,}")
    print(f"Overall missing percentage: {missing_percentage:.2f}%")

    missing_columns = df.isnull().sum()
    missing_columns = missing_columns[missing_columns > 0]

    print(f"Columns containing missing values: {len(missing_columns)}")

    print("\nTop 10 columns with missing values:")
    print(missing_columns.sort_values(ascending=False).head(10))

    print("\n========== DATA TYPE ANALYSIS ==========")
    print(df.dtypes.value_counts())

    print("\n========== TARGET VALIDATION ==========")

    if "TARGET" in df.columns:
        print(df["TARGET"].value_counts(dropna=False))
        print("\nTarget percentages:")
        print(df["TARGET"].value_counts(normalize=True) * 100)
    else:
        print("WARNING: TARGET column not found!")

    print("\n========== INFINITE VALUE CHECK ==========")

    numeric_df = df.select_dtypes(include="number")
    infinite_count = (
        numeric_df.isin([float("inf"), float("-inf")])
        .sum()
        .sum()
    )

    print(f"Infinite values: {infinite_count}")

    print("\nDataset quality validation completed.")


if __name__ == "__main__":
    validate_dataset()
