
"""
Duplicate Applicant ID Analysis
Home Credit Default Risk Prediction
"""

import pandas as pd


def analyze_duplicate_ids():
    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    id_column = "SK_ID_CURR"

    print("\n========== APPLICANT ID ANALYSIS ==========")

    total_records = len(df)
    unique_ids = df[id_column].nunique()
    missing_ids = df[id_column].isnull().sum()
    duplicate_ids = df[id_column].duplicated().sum()

    print(f"Total records: {total_records:,}")
    print(f"Unique applicant IDs: {unique_ids:,}")
    print(f"Missing applicant IDs: {missing_ids:,}")
    print(f"Duplicate ID occurrences: {duplicate_ids:,}")

    print("\n========== ID UNIQUENESS CHECK ==========")

    if unique_ids == total_records and missing_ids == 0:
        print("PASS: Every record has a unique applicant ID.")
    else:
        print("WARNING: Applicant ID integrity issue detected.")

    print("\n========== DUPLICATE ID EXAMPLES ==========")

    duplicate_rows = df[df[id_column].duplicated(keep=False)]

    if duplicate_rows.empty:
        print("No duplicate applicant IDs found.")
    else:
        print(duplicate_rows[[id_column, "TARGET"]].head(10))

    print("\nApplicant ID analysis completed.")


if __name__ == "__main__":
    analyze_duplicate_ids()
