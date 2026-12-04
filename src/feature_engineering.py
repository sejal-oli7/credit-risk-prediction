
"""
Feature Engineering
Home Credit Default Risk Prediction

Creates new numerical features from existing application data.
"""

import numpy as np
import pandas as pd


def create_features(df):
    """
    Create meaningful features for credit risk prediction.
    """

    df = df.copy()

    print("Creating new features...")

    # 1. Credit amount compared with applicant income
    df["CREDIT_INCOME_RATIO"] = (
        df["AMT_CREDIT"] /
        df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    # 2. Loan annuity compared with applicant income
    df["ANNUITY_INCOME_RATIO"] = (
        df["AMT_ANNUITY"] /
        df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    # 3. Goods price compared with credit amount
    df["GOODS_CREDIT_RATIO"] = (
        df["AMT_GOODS_PRICE"] /
        df["AMT_CREDIT"].replace(0, np.nan)
    )

    # 4. Approximate loan repayment duration in years
    df["CREDIT_TERM"] = (
        df["AMT_CREDIT"] /
        df["AMT_ANNUITY"].replace(0, np.nan)
    )

    # 5. Employment duration compared with age
    df["EMPLOYED_TO_AGE_RATIO"] = (
        df["DAYS_EMPLOYED"] /
        df["DAYS_BIRTH"].replace(0, np.nan)
    )

    # 6. Registration duration compared with age
    df["REGISTRATION_TO_AGE_RATIO"] = (
        df["DAYS_REGISTRATION"] /
        df["DAYS_BIRTH"].replace(0, np.nan)
    )

    print("Feature engineering completed!")

    return df


if __name__ == "__main__":

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    print("Original dataset shape:", df.shape)

    df_engineered = create_features(df)

    print("\nNew dataset shape:", df_engineered.shape)

    new_features = [
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "GOODS_CREDIT_RATIO",
        "CREDIT_TERM",
        "EMPLOYED_TO_AGE_RATIO",
        "REGISTRATION_TO_AGE_RATIO"
    ]

    print("\n========== NEW FEATURES ==========")

    print(df_engineered[new_features].describe())

    print("\nMissing values in new features:")

    print(df_engineered[new_features].isnull().sum())

    print("\nFeature engineering test completed successfully!")
