
"""
Decile-wise Risk Concentration and Cumulative Gains Analysis
Home Credit Default Risk Prediction

Ranks applicants by predicted default probability and evaluates
how effectively the model concentrates actual defaults in
the highest-risk deciles.

Uses saved validation predictions only.
Independent test data is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "reports/neural_network_individual_predictions.csv"
)

OUTPUT_DIR = Path("reports")

DECILE_OUTPUT = OUTPUT_DIR / (
    "neural_network_decile_risk_concentration.csv"
)

CUMULATIVE_OUTPUT = OUTPUT_DIR / (
    "neural_network_cumulative_gains.csv"
)

AUDIT_OUTPUT = OUTPUT_DIR / (
    "neural_network_decile_risk_audit.csv"
)

NUMBER_OF_DECILES = 10

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
]


# ============================================================
# VALIDATION HELPER
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


# ============================================================
# LOAD VALIDATION PREDICTIONS
# ============================================================

def load_data():

    print("=" * 75)
    print("DECILE-WISE RISK CONCENTRATION ANALYSIS")
    print("=" * 75)

    require(
        INPUT_FILE.exists(),
        f"Input file not found: {INPUT_FILE}",
    )

    df = pd.read_csv(INPUT_FILE)

    require(not df.empty, "Input dataset is empty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    require(
        not missing_columns,
        f"Missing required columns: {missing_columns}",
    )

    df = df[REQUIRED_COLUMNS].copy()

    require(
        df.notna().all().all(),
        "Missing values found in required columns.",
    )

    require(
        df["Applicant_ID"].is_unique,
        "Duplicate applicant IDs found.",
    )

    require(
        set(df["Actual_Default"].unique()).issubset({0, 1}),
        "Actual_Default must contain only 0 and 1.",
    )

    require(
        df["Actual_Default"].nunique() == 2,
        "Both default classes must be present.",
    )

    require(
        pd.api.types.is_numeric_dtype(
            df["Predicted_Probability"]
        ),
        "Predicted probabilities must be numeric.",
    )

    probabilities = df["Predicted_Probability"].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities detected.",
    )

    require(
        ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Probabilities must be between 0 and 1.",
    )

    print(f"Validation applicants: {len(df):,}")
    print("Input validation passed.")

    return df


# ============================================================
# ASSIGN RISK DECILES
# ============================================================

def assign_deciles(df):

    print("\nRanking applicants by predicted risk...")

    ranked = df.sort_values(
        by=[
            "Predicted_Probability",
            "Applicant_ID",
        ],
        ascending=[
            False,
            True,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    total_applicants = len(ranked)

    # Rank starts at 1.
    ranked["Risk_Rank"] = np.arange(
        1,
        total_applicants + 1,
    )

    # Decile 1 = highest predicted default probability.
    # Decile 10 = lowest predicted default probability.
    ranked["Risk_Decile"] = np.ceil(
        ranked["Risk_Rank"]
        * NUMBER_OF_DECILES
        / total_applicants
    ).astype(int)

    ranked["Risk_Decile"] = ranked[
        "Risk_Decile"
    ].clip(
        1,
        NUMBER_OF_DECILES,
    )

    require(
        ranked["Risk_Decile"].nunique() == NUMBER_OF_DECILES,
        "Not all ten deciles were generated.",
    )

    print("Ten risk deciles assigned successfully.")

    return ranked


# ============================================================
# DECILE-WISE ANALYSIS
# ============================================================

def calculate_decile_metrics(ranked):

    print("\nCalculating decile-wise metrics...")

    total_defaults = int(
        ranked["Actual_Default"].sum()
    )

    total_applicants = len(ranked)

    overall_default_rate = (
        total_defaults / total_applicants
    )

    results = []

    for decile in range(1, NUMBER_OF_DECILES + 1):

        group = ranked[
            ranked["Risk_Decile"] == decile
        ]

        applicants = len(group)

        defaults = int(
            group["Actual_Default"].sum()
        )

        non_defaults = applicants - defaults

        default_rate = defaults / applicants

        default_concentration = (
            defaults / total_defaults
        )

        decile_lift = (
            default_rate / overall_default_rate
        )

        results.append({

            "Risk_Decile": decile,

            "Risk_Level": (
                "Highest Risk"
                if decile == 1
                else "Lowest Risk"
                if decile == NUMBER_OF_DECILES
                else f"Decile {decile}"
            ),

            "Applicants": applicants,

            "Non_Default_Count": non_defaults,

            "Default_Count": defaults,

            "Applicant_Share": (
                applicants / total_applicants
            ),

            "Observed_Default_Rate": default_rate,

            "Default_Concentration": (
                default_concentration
            ),

            "Decile_Lift": decile_lift,

            "Mean_Predicted_Probability": (
                group["Predicted_Probability"].mean()
            ),

            "Min_Predicted_Probability": (
                group["Predicted_Probability"].min()
            ),

            "Max_Predicted_Probability": (
                group["Predicted_Probability"].max()
            ),
        })

    decile_df = pd.DataFrame(results)

    require(
        decile_df["Applicants"].sum() == total_applicants,
        "Decile applicant counts do not match total.",
    )

    require(
        decile_df["Default_Count"].sum() == total_defaults,
        "Decile default counts do not match total.",
    )

    return decile_df


# ============================================================
# CUMULATIVE GAINS AND LIFT
# ============================================================

def calculate_cumulative_metrics(decile_df):

    print("\nCalculating cumulative gains and lift...")

    total_applicants = int(
        decile_df["Applicants"].sum()
    )

    total_defaults = int(
        decile_df["Default_Count"].sum()
    )

    overall_default_rate = (
        total_defaults / total_applicants
    )

    cumulative = decile_df.copy()

    cumulative["Cumulative_Applicants"] = (
        cumulative["Applicants"].cumsum()
    )

    cumulative["Cumulative_Defaults"] = (
        cumulative["Default_Count"].cumsum()
    )

    cumulative["Cumulative_Applicant_Share"] = (
        cumulative["Cumulative_Applicants"]
        / total_applicants
    )

    cumulative["Cumulative_Default_Capture_Rate"] = (
        cumulative["Cumulative_Defaults"]
        / total_defaults
    )

    # Random-ranking baseline.
    cumulative["Random_Baseline_Capture_Rate"] = (
        cumulative["Cumulative_Applicant_Share"]
    )

    # Cumulative gains curve.
    cumulative["Cumulative_Gains"] = (
        cumulative["Cumulative_Default_Capture_Rate"]
    )

    # Cumulative lift relative to random ranking.
    cumulative["Cumulative_Lift"] = (
        cumulative["Cumulative_Default_Capture_Rate"]
        / cumulative["Cumulative_Applicant_Share"]
    )

    # Expected defaults under random ranking.
    cumulative["Expected_Defaults_Random"] = (
        cumulative["Cumulative_Applicants"]
        * overall_default_rate
    )

    return cumulative


# ============================================================
# TOP-RISK CONCENTRATION SUMMARY
# ============================================================

def calculate_top_risk_summary(cumulative_df):

    print("\nCalculating top-risk concentration...")

    results = []

    for decile in range(1, NUMBER_OF_DECILES + 1):

        row = cumulative_df[
            cumulative_df["Risk_Decile"] == decile
        ].iloc[0]

        results.append({

            "Top_Risk_Deciles": decile,

            "Applicants_Included": (
                int(row["Cumulative_Applicants"])
            ),

            "Applicant_Share": (
                row["Cumulative_Applicant_Share"]
            ),

            "Captured_Defaults": (
                int(row["Cumulative_Defaults"])
            ),

            "Default_Capture_Rate": (
                row["Cumulative_Default_Capture_Rate"]
            ),

            "Random_Baseline": (
                row["Random_Baseline_Capture_Rate"]
            ),

            "Cumulative_Lift": (
                row["Cumulative_Lift"]
            ),
        })

    return pd.DataFrame(results)


# ============================================================
# AUDIT REPORT
# ============================================================

def create_audit_report(
    original_df,
    ranked_df,
    decile_df,
    cumulative_df,
):

    print("\nCreating audit report...")

    checks = []

    def add_check(name, passed, details):

        checks.append({

            "Audit_Check": name,

            "Status": "PASS" if passed else "FAIL",

            "Details": details,

        })

    add_check(
        "Validation prediction input",
        len(original_df) > 0,
        f"{len(original_df)} validation predictions loaded.",
    )

    add_check(
        "Applicant ID uniqueness",
        original_df["Applicant_ID"].is_unique,
        "Each applicant appears exactly once.",
    )

    add_check(
        "Probability range",
        original_df["Predicted_Probability"].between(
            0, 1
        ).all(),
        "All probabilities are within [0, 1].",
    )

    add_check(
        "Risk ranking direction",
        ranked_df["Predicted_Probability"].is_monotonic_decreasing,
        "Decile 1 contains the highest-risk applicants.",
    )

    add_check(
        "Decile coverage",
        decile_df["Risk_Decile"].tolist()
        == list(range(1, NUMBER_OF_DECILES + 1)),
        "All ten deciles are present.",
    )

    add_check(
        "Applicant count consistency",
        decile_df["Applicants"].sum() == len(original_df),
        "All applicants are assigned exactly once.",
    )

    add_check(
        "Default count consistency",
        decile_df["Default_Count"].sum()
        == original_df["Actual_Default"].sum(),
        "All observed defaults are retained.",
    )

    add_check(
        "Cumulative capture consistency",
        np.isclose(
            cumulative_df.iloc[-1][
                "Cumulative_Default_Capture_Rate"
            ],
            1.0,
        ),
        "Final cumulative capture rate equals 100%.",
    )

    add_check(
        "Output file verification",
        DECILE_OUTPUT.exists()
        and CUMULATIVE_OUTPUT.exists(),
        "Decile and cumulative results files exist.",
    )

    audit_df = pd.DataFrame(checks)

    audit_df.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    print(audit_df.to_string(index=False))

    require(
        (audit_df["Status"] == "PASS").all(),
        "One or more audit checks failed.",
    )

    return audit_df


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    decile_df,
    cumulative_df,
    top_risk_df,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    decile_df.to_csv(
        DECILE_OUTPUT,
        index=False,
        float_format="%.8f",
    )

    cumulative_df.to_csv(
        CUMULATIVE_OUTPUT,
        index=False,
        float_format="%.8f",
    )

    print("\nResults saved:")
    print(DECILE_OUTPUT)

    print(CUMULATIVE_OUTPUT)

    print("\nTOP-RISK CONCENTRATION SUMMARY")

    print(
        top_risk_df[
            [
                "Top_Risk_Deciles",
                "Applicant_Share",
                "Default_Capture_Rate",
                "Cumulative_Lift",
            ]
        ].to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    ranked = assign_deciles(df)

    decile_df = calculate_decile_metrics(
        ranked
    )

    cumulative_df = calculate_cumulative_metrics(
        decile_df
    )

    top_risk_df = calculate_top_risk_summary(
        cumulative_df
    )

    save_results(
        decile_df,
        cumulative_df,
        top_risk_df,
    )

    create_audit_report(
        df,
        ranked,
        decile_df,
        cumulative_df,
    )

    print("\n" + "=" * 75)
    print("DECILE RISK CONCENTRATION ANALYSIS COMPLETED")
    print("=" * 75)

    print("Validation predictions only.")
    print("Independent test set was not accessed.")


if __name__ == "__main__":
    main()
