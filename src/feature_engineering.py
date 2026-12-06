
"""
Feature Engineering
Home Credit Default Risk Prediction

Creates numerical features from existing application data.
"""

import numpy as np
import pandas as pd


def create_features(df):
    """Create meaningful features for credit risk prediction."""

    df = df.copy()

    print("Creating new features...")

    # Existing 6 ratio features

    df["CREDIT_INCOME_RATIO"] = (
        df["AMT_CREDIT"] /
        df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    df["ANNUITY_INCOME_RATIO"] = (
        df["AMT_ANNUITY"] /
        df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    df["GOODS_CREDIT_RATIO"] = (
        df["AMT_GOODS_PRICE"] /
        df["AMT_CREDIT"].replace(0, np.nan)
    )

    df["CREDIT_TERM"] = (
        df["AMT_CREDIT"] /
        df["AMT_ANNUITY"].replace(0, np.nan)
    )

    df["EMPLOYED_TO_AGE_RATIO"] = (
        df["DAYS_EMPLOYED"].replace(365243, np.nan) /
        df["DAYS_BIRTH"].replace(0, np.nan)
    )

    df["REGISTRATION_TO_AGE_RATIO"] = (
        df["DAYS_REGISTRATION"] /
        df["DAYS_BIRTH"].replace(0, np.nan)
    )

    # New feature 1: Applicant age in years
    df["AGE_YEARS"] = (
        -df["DAYS_BIRTH"] / 365.25
    )

    # New feature 2: Employment duration in years
    # 365243 is a special placeholder, not a real duration.
    employment_days = df["DAYS_EMPLOYED"].replace(
        365243, np.nan
    )

    df["EMPLOYMENT_YEARS"] = (
        -employment_days / 365.25
    )

    # New feature 3: Income per family member
    family_size = df["CNT_FAM_MEMBERS"].replace(0, np.nan)

    df["INCOME_PER_FAMILY_MEMBER"] = (
        df["AMT_INCOME_TOTAL"] / family_size
    )

    # New feature 4: Credit amount per family member
    df["CREDIT_PER_FAMILY_MEMBER"] = (
        df["AMT_CREDIT"] / family_size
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
        "REGISTRATION_TO_AGE_RATIO",
        "AGE_YEARS",
        "EMPLOYMENT_YEARS",
        "INCOME_PER_FAMILY_MEMBER",
        "CREDIT_PER_FAMILY_MEMBER",
    ]

    print("\n========== ENGINEERED FEATURES ==========")
    print(df_engineered[new_features].describe())

    print("\n========== MISSING VALUES ==========")
    print(df_engineered[new_features].isnull().sum())

    print("\n========== INFINITE VALUES ==========")
    print(
        np.isinf(
            df_engineered[new_features].select_dtypes(
                include="number"
            )
        ).sum()
    )

    print("\nFeature engineering test completed successfully!")
