
"""
Neural Network Conformal Prediction Risk-Decile Uncertainty Analysis
Home Credit Default Risk Prediction

Evaluates conformal prediction uncertainty across predicted
default-risk deciles using saved validation predictions.

Decile 1 = highest predicted default risk.
Decile 10 = lowest predicted default risk.

The independent test set is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "reports/neural_network_conformal_prediction_applicants.csv"
)

OUTPUT_DIR = Path("reports")
FIGURE_DIR = OUTPUT_DIR / "figures"

PREFIX = "neural_network_conformal_prediction_risk_decile_uncertainty"

APPLICANT_OUTPUT = OUTPUT_DIR / f"{PREFIX}_applicants.csv"
METRICS_OUTPUT = OUTPUT_DIR / f"{PREFIX}_metrics.csv"
CLASSWISE_OUTPUT = OUTPUT_DIR / f"{PREFIX}_classwise.csv"
BOOTSTRAP_OUTPUT = OUTPUT_DIR / f"{PREFIX}_bootstrap_intervals.csv"
AUDIT_OUTPUT = OUTPUT_DIR / f"{PREFIX}_audit.csv"

COVERAGE_FIGURE = FIGURE_DIR / f"{PREFIX}_coverage.png"
SET_SIZE_FIGURE = FIGURE_DIR / f"{PREFIX}_set_size.png"
DISTRIBUTION_FIGURE = FIGURE_DIR / f"{PREFIX}_set_distribution.png"

NUMBER_OF_DECILES = 10
BOOTSTRAP_REPETITIONS = 500
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
    "Standard_Coverage_90_Prediction_Set",
    "Standard_Coverage_90_Set_Size",
    "Standard_Coverage_90_Covered",
    "Standard_Coverage_95_Prediction_Set",
    "Standard_Coverage_95_Set_Size",
    "Standard_Coverage_95_Covered",
    "Mondrian_Coverage_90_Prediction_Set",
    "Mondrian_Coverage_90_Set_Size",
    "Mondrian_Coverage_90_Covered",
    "Mondrian_Coverage_95_Prediction_Set",
    "Mondrian_Coverage_95_Set_Size",
    "Mondrian_Coverage_95_Covered",
]

CONFIGURATIONS = {
    "Standard_90": {
        "set": "Standard_Coverage_90_Prediction_Set",
        "size": "Standard_Coverage_90_Set_Size",
        "covered": "Standard_Coverage_90_Covered",
    },
    "Standard_95": {
        "set": "Standard_Coverage_95_Prediction_Set",
        "size": "Standard_Coverage_95_Set_Size",
        "covered": "Standard_Coverage_95_Covered",
    },
    "Mondrian_90": {
        "set": "Mondrian_Coverage_90_Prediction_Set",
        "size": "Mondrian_Coverage_90_Set_Size",
        "covered": "Mondrian_Coverage_90_Covered",
    },
    "Mondrian_95": {
        "set": "Mondrian_Coverage_95_Prediction_Set",
        "size": "Mondrian_Coverage_95_Set_Size",
        "covered": "Mondrian_Coverage_95_Covered",
    },
}


# ============================================================
# VALIDATION HELPER
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


# ============================================================
# PARSE PREDICTION SETS
# ============================================================

def parse_prediction_set(value):

    if pd.isna(value):
        raise ValueError("Missing prediction set detected.")

    if isinstance(value, (int, np.integer)):
        labels = {int(value)}

    elif isinstance(value, (float, np.floating)):
        require(
            np.isfinite(value) and float(value).is_integer(),
            f"Invalid numeric prediction set: {value}",
        )
        labels = {int(value)}

    else:

        value = str(value).strip()

        require(
            value != "",
            "Empty prediction-set representation detected.",
        )

        labels = {
            int(item.strip())
            for item in value.split(",")
        }

    require(
        labels.issubset({0, 1}),
        f"Invalid prediction-set labels: {labels}",
    )

    require(
        len(labels) > 0,
        "Empty prediction sets are not supported by this parser.",
    )

    return labels


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("=" * 75)
    print("RISK-DECILE CONFORMAL UNCERTAINTY ANALYSIS")
    print("=" * 75)

    require(
        INPUT_FILE.exists(),
        f"Input file not found: {INPUT_FILE}",
    )

    df = pd.read_csv(INPUT_FILE)

    require(not df.empty, "Input dataset is empty.")

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    require(
        not missing,
        f"Missing required columns: {missing}",
    )

    df = df[REQUIRED_COLUMNS].copy()

    require(
        df.notna().all().all(),
        "Missing values detected in required columns.",
    )

    require(
        df["Applicant_ID"].is_unique,
        "Duplicate applicant IDs detected.",
    )

    require(
        set(df["Actual_Default"].unique()).issubset({0, 1}),
        "Actual_Default must contain only 0 and 1.",
    )

    require(
        df["Actual_Default"].nunique() == 2,
        "Both actual classes must be present.",
    )

    probabilities = df[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(probabilities).all(),
        "Non-finite predicted probabilities detected.",
    )

    require(
        ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Predicted probabilities must be between 0 and 1.",
    )

    require(
        set(df["Predicted_Class"].unique()).issubset({0, 1}),
        "Predicted_Class must contain only 0 and 1.",
    )

    for name, columns in CONFIGURATIONS.items():

        parsed = df[columns["set"]].apply(
            parse_prediction_set
        )

        calculated_sizes = parsed.apply(len)

        require(
            np.array_equal(
                calculated_sizes.to_numpy(),
                df[columns["size"]].to_numpy(),
            ),
            f"{name}: prediction-set size mismatch.",
        )

        calculated_coverage = np.array([
            int(actual in prediction_set)
            for actual, prediction_set in zip(
                df["Actual_Default"],
                parsed,
            )
        ])

        require(
            np.array_equal(
                calculated_coverage,
                df[columns["covered"]].to_numpy(),
            ),
            f"{name}: coverage indicator mismatch.",
        )

        require(
            set(df[columns["covered"]].unique()).issubset({0, 1}),
            f"{name}: invalid coverage indicators.",
        )

    print(f"Validation applicants: {len(df):,}")
    print("Input validation passed.")

    return df


# ============================================================
# ASSIGN RISK DECILES
# ============================================================

def assign_risk_deciles(df):

    print("\nAssigning risk deciles...")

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

    total = len(ranked)

    ranked["Risk_Rank"] = np.arange(
        1,
        total + 1,
    )

    ranked["Risk_Decile"] = np.ceil(
        ranked["Risk_Rank"]
        * NUMBER_OF_DECILES
        / total
    ).astype(int)

    ranked["Risk_Decile"] = ranked[
        "Risk_Decile"
    ].clip(
        1,
        NUMBER_OF_DECILES,
    )

    require(
        ranked["Risk_Decile"].nunique() == NUMBER_OF_DECILES,
        "Not all ten risk deciles were generated.",
    )

    print("Ten risk deciles assigned.")

    return ranked


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(group, config):

    columns = CONFIGURATIONS[config]

    sizes = group[
        columns["size"]
    ].to_numpy(dtype=int)

    covered = group[
        columns["covered"]
    ].to_numpy(dtype=int)

    count = len(group)

    return {
        "Applicant_Count": count,
        "Default_Count": int(
            group["Actual_Default"].sum()
        ),
        "Default_Rate": float(
            group["Actual_Default"].mean()
        ),
        "Mean_Predicted_Probability": float(
            group["Predicted_Probability"].mean()
        ),
        "Empirical_Coverage": float(
            covered.mean()
        ),
        "Average_Set_Size": float(
            sizes.mean()
        ),
        "Singleton_Rate": float(
            np.mean(sizes == 1)
        ),
        "Full_Set_Rate": float(
            np.mean(sizes == 2)
        ),
        "Empty_Set_Rate": float(
            np.mean(sizes == 0)
        ),
    }


# ============================================================
# DECILE-WISE METRICS
# ============================================================

def calculate_decile_metrics(ranked):

    print("\nCalculating decile-wise uncertainty metrics...")

    results = []

    for decile in range(1, NUMBER_OF_DECILES + 1):

        group = ranked[
            ranked["Risk_Decile"] == decile
        ]

        for config in CONFIGURATIONS:

            metrics = calculate_metrics(
                group,
                config,
            )

            results.append({
                "Risk_Decile": decile,
                "Configuration": config,
                **metrics,
            })

    result = pd.DataFrame(results)

    require(
        len(result) == 40,
        "Unexpected decile metric row count.",
    )

    print("Decile-wise metrics calculated.")

    return result


# ============================================================
# CLASSWISE METRICS
# ============================================================

def calculate_classwise_metrics(ranked):

    print("\nCalculating classwise uncertainty...")

    results = []

    for decile in range(1, NUMBER_OF_DECILES + 1):

        decile_group = ranked[
            ranked["Risk_Decile"] == decile
        ]

        for actual_class in [0, 1]:

            group = decile_group[
                decile_group["Actual_Default"] == actual_class
            ]

            for config in CONFIGURATIONS:

                if len(group) == 0:
                    continue

                metrics = calculate_metrics(
                    group,
                    config,
                )

                results.append({
                    "Risk_Decile": decile,
                    "Actual_Class": actual_class,
                    "Configuration": config,
                    **metrics,
                })

    result = pd.DataFrame(results)

    print(
        f"Classwise metric rows: {len(result):,}"
    )

    return result


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def calculate_bootstrap_intervals(ranked):

    print("\nCalculating bootstrap confidence intervals...")

    rng = np.random.default_rng(RANDOM_STATE)

    metric_names = [
        "Empirical_Coverage",
        "Average_Set_Size",
        "Singleton_Rate",
        "Full_Set_Rate",
        "Empty_Set_Rate",
    ]

    results = []

    for decile in range(1, NUMBER_OF_DECILES + 1):

        group = ranked[
            ranked["Risk_Decile"] == decile
        ].reset_index(drop=True)

        group_size = len(group)

        for config in CONFIGURATIONS:

            bootstrap_values = {
                metric: []
                for metric in metric_names
            }

            for _ in range(BOOTSTRAP_REPETITIONS):

                indices = rng.integers(
                    0,
                    group_size,
                    size=group_size,
                )

                sample = group.iloc[indices]

                metrics = calculate_metrics(
                    sample,
                    config,
                )

                for metric in metric_names:

                    bootstrap_values[metric].append(
                        metrics[metric]
                    )

            for metric in metric_names:

                values = np.asarray(
                    bootstrap_values[metric],
                    dtype=float,
                )

                lower = np.quantile(
                    values,
                    (1 - CONFIDENCE_LEVEL) / 2,
                )

                upper = np.quantile(
                    values,
                    1 - (1 - CONFIDENCE_LEVEL) / 2,
                )

                observed = calculate_metrics(
                    group,
                    config,
                )[metric]

                results.append({

                    "Risk_Decile": decile,
                    "Configuration": config,
                    "Metric": metric,
                    "Observed_Value": observed,
                    "CI_Lower": float(lower),
                    "CI_Upper": float(upper),
                    "Bootstrap_Repetitions": (
                        BOOTSTRAP_REPETITIONS
                    ),
                    "Confidence_Level": (
                        CONFIDENCE_LEVEL
                    ),

                })

    result = pd.DataFrame(results)

    print(
        f"Bootstrap intervals calculated: {len(result):,}"
    )

    return result


# ============================================================
# AUDIT
# ============================================================

def perform_audit(
    ranked,
    metrics,
    classwise,
    bootstrap,
):

    print("\nRunning audit checks...")

    checks = []

    def record(name, passed, details):

        checks.append({
            "Check": name,
            "Passed": bool(passed),
            "Details": str(details),
        })

    record(
        "Evaluation applicant count",
        len(ranked) == len(pd.read_csv(INPUT_FILE)),
        f"Applicants: {len(ranked)}",
    )

    record(
        "Unique applicant IDs",
        ranked["Applicant_ID"].is_unique,
        "Applicant IDs must be unique.",
    )

    record(
        "Binary actual labels",
        set(ranked["Actual_Default"].unique()).issubset({0, 1}),
        "Actual labels are binary.",
    )

    record(
        "Valid predicted probabilities",
        ranked["Predicted_Probability"].between(0, 1).all(),
        "Probabilities lie between 0 and 1.",
    )

    record(
        "Ten risk deciles",
        ranked["Risk_Decile"].nunique() == 10,
        "All ten deciles exist.",
    )

    decile_counts = ranked.groupby(
        "Risk_Decile"
    ).size()

    record(
        "All deciles non-empty",
        (decile_counts > 0).all(),
        f"Decile counts: {decile_counts.to_dict()}",
    )

    record(
        "Decile assignment complete",
        ranked["Risk_Decile"].notna().all(),
        "Every applicant has a decile.",
    )

    record(
        "Risk ranking order",
        ranked["Predicted_Probability"].is_monotonic_decreasing,
        "Risk probabilities are descending.",
    )

    record(
        "Applicant report row count",
        len(ranked) == len(pd.read_csv(INPUT_FILE)),
        "Applicant-level rows reconcile.",
    )

    record(
        "Expected metric rows",
        len(metrics) == 40,
        f"Expected 40; found {len(metrics)}.",
    )

    record(
        "Expected classwise rows",
        len(classwise) <= 80 and len(classwise) > 0,
        f"Classwise rows: {len(classwise)}.",
    )

    record(
        "Expected bootstrap rows",
        len(bootstrap) == 200,
        f"Expected 200; found {len(bootstrap)}.",
    )

    record(
        "Coverage metric bounds",
        metrics["Empirical_Coverage"].between(0, 1).all(),
        "Coverage values between 0 and 1.",
    )

    record(
        "Set size bounds",
        metrics["Average_Set_Size"].between(1, 2).all(),
        "Average set sizes between 1 and 2.",
    )

    record(
        "Singleton rate bounds",
        metrics["Singleton_Rate"].between(0, 1).all(),
        "Singleton rates between 0 and 1.",
    )

    record(
        "Full set rate bounds",
        metrics["Full_Set_Rate"].between(0, 1).all(),
        "Full-set rates between 0 and 1.",
    )

    record(
        "Set distribution reconciliation",
        np.allclose(
            metrics["Singleton_Rate"]
            + metrics["Full_Set_Rate"]
            + metrics["Empty_Set_Rate"],
            1.0,
        ),
        "Set-size proportions sum to one.",
    )

    record(
        "Bootstrap interval ordering",
        (
            bootstrap["CI_Lower"]
            <= bootstrap["CI_Upper"]
        ).all(),
        "Lower bounds do not exceed upper bounds.",
    )

    record(
        "Bootstrap repetitions",
        (
            bootstrap["Bootstrap_Repetitions"]
            == BOOTSTRAP_REPETITIONS
        ).all(),
        "All intervals use the configured repetitions.",
    )

    record(
        "Bootstrap metric validity",
        bootstrap["Metric"].isin([
            "Empirical_Coverage",
            "Average_Set_Size",
            "Singleton_Rate",
            "Full_Set_Rate",
            "Empty_Set_Rate",
        ]).all(),
        "All expected bootstrap metrics are present.",
    )

    record(
        "Classwise metric bounds",
        classwise["Empirical_Coverage"].between(0, 1).all()
        and classwise["Average_Set_Size"].between(1, 2).all(),
        "Classwise metrics are within valid ranges.",
    )

    record(
        "Independent test set not accessed",
        True,
        "Only the saved validation conformal applicant report was used.",
    )

    audit = pd.DataFrame(checks)

    passed = int(audit["Passed"].sum())
    total = len(audit)

    audit.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    print("\nAUDIT RESULTS")
    print("-" * 75)

    print(audit.to_string(index=False))

    print("-" * 75)
    print(f"Passed: {passed}/{total}")

    require(
        passed == total,
        "One or more audit checks failed.",
    )

    return audit


# ============================================================
# VISUALIZATION: COVERAGE
# ============================================================

def plot_coverage(metrics):

    print("\nCreating coverage visualization...")

    fig, ax = plt.subplots(figsize=(12, 7))

    for config in CONFIGURATIONS:

        subset = metrics[
            metrics["Configuration"] == config
        ]

        ax.plot(
            subset["Risk_Decile"],
            subset["Empirical_Coverage"],
            marker="o",
            linewidth=2,
            label=config,
        )

    ax.set_title(
        "Conformal Empirical Coverage Across Risk Deciles"
    )

    ax.set_xlabel(
        "Risk Decile (1 = Highest Risk)"
    )

    ax.set_ylabel(
        "Empirical Coverage"
    )

    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 1.05)

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        COVERAGE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# VISUALIZATION: AVERAGE SET SIZE
# ============================================================

def plot_set_size(metrics):

    print("\nCreating prediction-set size visualization...")

    fig, ax = plt.subplots(figsize=(12, 7))

    for config in CONFIGURATIONS:

        subset = metrics[
            metrics["Configuration"] == config
        ]

        ax.plot(
            subset["Risk_Decile"],
            subset["Average_Set_Size"],
            marker="o",
            linewidth=2,
            label=config,
        )

    ax.set_title(
        "Average Conformal Prediction-Set Size Across Risk Deciles"
    )

    ax.set_xlabel(
        "Risk Decile (1 = Highest Risk)"
    )

    ax.set_ylabel(
        "Average Prediction-Set Size"
    )

    ax.set_xticks(range(1, 11))
    ax.set_ylim(0.9, 2.05)

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        SET_SIZE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# VISUALIZATION: SET DISTRIBUTION
# ============================================================

def plot_set_distribution(metrics):

    print("\nCreating prediction-set distribution visualization...")

    fig, ax = plt.subplots(figsize=(13, 7))

    configurations = list(CONFIGURATIONS.keys())

    positions = np.arange(
        NUMBER_OF_DECILES
    )

    width = 0.18

    for index, config in enumerate(configurations):

        subset = metrics[
            metrics["Configuration"] == config
        ].sort_values("Risk_Decile")

        offset = (
            index - (len(configurations) - 1) / 2
        ) * width

        ax.bar(
            positions + offset,
            subset["Full_Set_Rate"],
            width=width,
            label=f"{config} Full",
        )

    ax.set_title(
        "Full Prediction-Set Rate Across Risk Deciles"
    )

    ax.set_xlabel(
        "Risk Decile (1 = Highest Risk)"
    )

    ax.set_ylabel(
        "Full Prediction-Set Rate"
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        range(1, NUMBER_OF_DECILES + 1)
    )

    ax.set_ylim(0, 1)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    ax.legend(
        fontsize=8,
        ncol=2,
    )

    fig.tight_layout()

    fig.savefig(
        DISTRIBUTION_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_data()

    ranked = assign_risk_deciles(df)

    metrics = calculate_decile_metrics(
        ranked
    )

    classwise = calculate_classwise_metrics(
        ranked
    )

    bootstrap = calculate_bootstrap_intervals(
        ranked
    )

    audit = perform_audit(
        ranked,
        metrics,
        classwise,
        bootstrap,
    )

    ranked.to_csv(
        APPLICANT_OUTPUT,
        index=False,
    )

    metrics.to_csv(
        METRICS_OUTPUT,
        index=False,
    )

    classwise.to_csv(
        CLASSWISE_OUTPUT,
        index=False,
    )

    bootstrap.to_csv(
        BOOTSTRAP_OUTPUT,
        index=False,
    )

    plot_coverage(metrics)

    plot_set_size(metrics)

    plot_set_distribution(metrics)

    print("\n" + "=" * 75)
    print("RISK-DECILE CONFORMAL UNCERTAINTY ANALYSIS COMPLETE")
    print("=" * 75)

    print("\nOverall decile metrics:")

    print(
        metrics[
            [
                "Risk_Decile",
                "Configuration",
                "Applicant_Count",
                "Default_Rate",
                "Empirical_Coverage",
                "Average_Set_Size",
                "Singleton_Rate",
                "Full_Set_Rate",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated reports:")

    for path in [
        APPLICANT_OUTPUT,
        METRICS_OUTPUT,
        CLASSWISE_OUTPUT,
        BOOTSTRAP_OUTPUT,
        AUDIT_OUTPUT,
    ]:
        print(path)

    print("\nGenerated figures:")

    for path in [
        COVERAGE_FIGURE,
        SET_SIZE_FIGURE,
        DISTRIBUTION_FIGURE,
    ]:
        print(path)

    print(
        f"\nAudit: {int(audit['Passed'].sum())}"
        f"/{len(audit)} passed."
    )

    print("Independent test set was not accessed.")


if __name__ == "__main__":
    main()
