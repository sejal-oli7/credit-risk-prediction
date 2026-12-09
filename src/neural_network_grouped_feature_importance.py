
"""
Grouped Neural Network Feature Importance
Home Credit Default Risk Prediction

Aggregates individual permutation importance values
by their original feature family.

Uses the existing validation permutation report.
Does not retrain the model or use test data.

Note:
This is an aggregation of individual feature importances,
not a joint group permutation experiment.
"""

import os

import pandas as pd


INPUT_PATH = (
    "reports/neural_network_permutation_importance.csv"
)

OUTPUT_PATH = (
    "reports/neural_network_grouped_feature_importance.csv"
)


def get_original_feature_name(feature_name):

    """
    Remove preprocessing prefixes and one-hot encoded
    category suffixes to identify original feature families.
    """

    # Remove ColumnTransformer prefix.

    if "__" in feature_name:
        feature_name = feature_name.split("__", 1)[1]

    # One-hot encoded features have category suffixes.
    # Examples:
    # CODE_GENDER_F -> CODE_GENDER
    # NAME_EDUCATION_TYPE_Higher education -> NAME_EDUCATION_TYPE

    known_categorical_features = [
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "NAME_TYPE_SUITE",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "OCCUPATION_TYPE",
        "WEEKDAY_APPR_PROCESS_START",
        "ORGANIZATION_TYPE",
        "FONDKAPREMONT_MODE",
        "HOUSETYPE_MODE",
        "WALLSMATERIAL_MODE",
        "EMERGENCYSTATE_MODE",
    ]

    for original_name in known_categorical_features:

        if feature_name.startswith(original_name + "_"):
            return original_name

    return feature_name


def load_importance_data():

    print("\nLoading permutation importance report...")

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Input report not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Feature",
        "ROC-AUC Importance Mean",
        "ROC-AUC Importance Std",
        "Average Precision Importance Mean",
        "Average Precision Importance Std",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input report is empty.")

    print("Individual features loaded:", len(df))

    return df


def aggregate_group_importance(df):

    print("\nGrouping original feature families...")

    df = df.copy()

    df["Feature Group"] = df["Feature"].apply(
        get_original_feature_name
    )

    grouped = (
        df.groupby("Feature Group")
        .agg(
            Feature_Count=("Feature", "count"),

            ROC_AUC_Importance_Sum=(
                "ROC-AUC Importance Mean",
                "sum"
            ),

            ROC_AUC_Importance_Mean=(
                "ROC-AUC Importance Mean",
                "mean"
            ),

            ROC_AUC_Importance_Max=(
                "ROC-AUC Importance Mean",
                "max"
            ),

            Average_Precision_Importance_Sum=(
                "Average Precision Importance Mean",
                "sum"
            ),

            Average_Precision_Importance_Mean=(
                "Average Precision Importance Mean",
                "mean"
            ),

            Average_Precision_Importance_Max=(
                "Average Precision Importance Mean",
                "max"
            ),
        )
        .reset_index()
    )

    grouped = grouped.sort_values(
        by="ROC_AUC_Importance_Sum",
        ascending=False
    ).reset_index(drop=True)

    grouped.insert(
        0,
        "ROC-AUC Group Rank",
        range(1, len(grouped) + 1)
    )

    return grouped


def main():

    print("=" * 75)
    print("GROUPED NEURAL NETWORK FEATURE IMPORTANCE")
    print("=" * 75)

    df = load_importance_data()

    grouped_df = aggregate_group_importance(df)

    print("\n========== TOP 20 FEATURE GROUPS ==========")

    print(
        grouped_df.head(20).to_string(
            index=False,
            formatters={
                "ROC_AUC_Importance_Sum": "{:.6f}".format,
                "ROC_AUC_Importance_Mean": "{:.6f}".format,
                "ROC_AUC_Importance_Max": "{:.6f}".format,
                "Average_Precision_Importance_Sum": "{:.6f}".format,
                "Average_Precision_Importance_Mean": "{:.6f}".format,
                "Average_Precision_Importance_Max": "{:.6f}".format,
            }
        )
    )

    os.makedirs("reports", exist_ok=True)

    grouped_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== EXPERIMENT SUMMARY ==========")

    print("Individual features:", len(df))
    print("Feature groups:", len(grouped_df))
    print("Output:", OUTPUT_PATH)

    print("\nGrouped feature importance completed!")


if __name__ == "__main__":
    main()
