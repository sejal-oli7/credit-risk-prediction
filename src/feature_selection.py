
"""
Feature Selection using SelectKBest and ANOVA F-test
Home Credit Default Risk Prediction
"""

import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif

from src.feature_engineering import create_features
from src.data_split import split_data
from src.missing_value_preprocessing import preprocess_missing_values
from src.categorical_encoding import encode_categorical_features


def perform_feature_selection():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    # Step 1: Feature engineering
    print("\nApplying feature engineering...")
    df = create_features(df)

    # Step 2: Train-validation split
    print("\nSplitting dataset...")

    X_train, X_val, y_train, y_val = split_data(df)

    print("Training samples:", X_train.shape[0])
    print("Validation samples:", X_val.shape[0])

    # Step 3: Missing value preprocessing
    print("\nHandling missing values...")

    X_train, X_val, imputer = preprocess_missing_values(
        X_train,
        X_val
    )

    # Step 4: Categorical encoding
    print("\nEncoding categorical features...")

    X_train_encoded, X_val_encoded, encoder = (
        encode_categorical_features(X_train, X_val)
    )

    feature_names = encoder.get_feature_names_out()

    print("Encoded feature count:", len(feature_names))

    # Step 5: Feature selection
    print("\nSelecting top 30 features using ANOVA F-test...")

    k = min(30, X_train_encoded.shape[1])

    selector = SelectKBest(
        score_func=f_classif,
        k=k
    )

    selector.fit(X_train_encoded, y_train)

    # Get feature scores
    scores = selector.scores_
    p_values = selector.pvalues_

    results = pd.DataFrame({
        "feature": feature_names,
        "f_score": scores,
        "p_value": p_values,
        "selected": selector.get_support()
    })

    results["f_score"] = results["f_score"].replace(
        [np.inf, -np.inf], np.nan
    )

    results = results.sort_values(
        by="f_score",
        ascending=False,
        na_position="last"
    )

    # Save all feature scores
    results.to_csv(
        "reports/feature_selection_scores.csv",
        index=False
    )

    # Step 6: Transform training and validation data
    X_train_selected = selector.transform(X_train_encoded)
    X_val_selected = selector.transform(X_val_encoded)

    print("\n========== FEATURE SELECTION RESULTS ==========")

    print("Original encoded features:", len(feature_names))
    print("Selected features:", X_train_selected.shape[1])
    print("Training shape after selection:", X_train_selected.shape)
    print("Validation shape after selection:", X_val_selected.shape)

    print("\nTop 15 selected features:")

    print(
        results[results["selected"]][
            ["feature", "f_score", "p_value"]
        ].head(15).to_string(index=False)
    )

    print("\nSaved results to reports/feature_selection_scores.csv")
    print("\nFeature selection completed successfully.")


if __name__ == "__main__":
    perform_feature_selection()
