
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "reports/neural_network_conformal_prediction_applicants.csv"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

APPLICANT_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_applicants.csv"
)

SUMMARY_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_summary.csv"
)

CLASSWISE_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_classwise.csv"
)

ERROR_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_error_analysis.csv"
)

AUDIT_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_audit.csv"
)

ERROR_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_error_rate.png"
)

DISTRIBUTION_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_set_size_distribution.png"
)

CLASSWISE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_size_error_tradeoff_classwise_error_rate.png"
)

CONFIGURATIONS = [
    "Standard_Coverage_90",
    "Standard_Coverage_95",
    "Mondrian_Coverage_90",
    "Mondrian_Coverage_95",
]

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]

for configuration in CONFIGURATIONS:
    REQUIRED_COLUMNS.extend(
        [
            f"{configuration}_Prediction_Set",
            f"{configuration}_Set_Size",
            f"{configuration}_Covered",
        ]
    )


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return data


# ============================================================
# 3. VALIDATE INPUT DATA
# ============================================================

def validate_input(data):

    if data.empty:
        raise ValueError(
            "Input dataset is empty."
        )

    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values detected in required columns."
        )

    if data["Applicant_ID"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs detected."
        )

    if not set(data["Actual_Default"].unique()).issubset(
        {0, 1}
    ):
        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    if not set(data["Predicted_Class"].unique()).issubset(
        {0, 1}
    ):
        raise ValueError(
            "Predicted_Class must contain only 0 and 1."
        )

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite prediction probabilities detected."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            "Prediction probabilities must be in [0, 1]."
        )

    # Previous project threshold.
    expected_predictions = (
        probabilities >= 0.654183
    ).astype(int)

    mismatches = (
        data["Predicted_Class"].to_numpy()
        != expected_predictions
    )

    # Original probabilities are rounded in the CSV.
    if mismatches.sum() > 0:

        boundary_distance = np.abs(
            probabilities[mismatches] - 0.654183
        )

        if (
            boundary_distance > 0.000001
        ).any():

            raise ValueError(
                "Predicted_Class consistency check failed."
            )


# ============================================================
# 4. PARSE PREDICTION SETS
# ============================================================

def parse_prediction_set(value):

    if not isinstance(value, str):
        raise ValueError(
            f"Invalid prediction set value: {value}"
        )

    value = value.strip()

    if value == "":
        return set()

    try:
        parsed = {
            int(item.strip())
            for item in value.split(",")
        }
    except ValueError as error:
        raise ValueError(
            f"Invalid prediction set: {value}"
        ) from error

    if not parsed.issubset({0, 1}):
        raise ValueError(
            f"Unexpected class in prediction set: {value}"
        )

    if len(parsed) != len(value.split(",")):
        raise ValueError(
            f"Duplicate class in prediction set: {value}"
        )

    return parsed


# ============================================================
# 5. APPLICANT-LEVEL ANALYSIS
# ============================================================

def create_applicant_analysis(data):

    output = data[
        [
            "Applicant_ID",
            "Actual_Default",
            "Predicted_Probability",
            "Predicted_Class",
        ]
    ].copy()

    output["Point_Prediction_Correct"] = (
        output["Predicted_Class"]
        == output["Actual_Default"]
    ).astype(int)

    output["Point_Prediction_Error"] = (
        1 - output["Point_Prediction_Correct"]
    )

    records = []

    for configuration in CONFIGURATIONS:

        set_column = (
            f"{configuration}_Prediction_Set"
        )

        size_column = (
            f"{configuration}_Set_Size"
        )

        covered_column = (
            f"{configuration}_Covered"
        )

        prediction_sets = (
            data[set_column]
            .apply(parse_prediction_set)
        )

        actual_sizes = (
            prediction_sets.apply(len)
        )

        reported_sizes = (
            pd.to_numeric(
                data[size_column],
                errors="raise",
            ).astype(int)
        )

        if not actual_sizes.equals(
            reported_sizes.reset_index(drop=True)
        ):
            raise ValueError(
                f"Set-size mismatch in {configuration}."
            )

        covered_values = np.array(
            [
                int(
                    actual in prediction_set
                )
                for actual, prediction_set in zip(
                    data["Actual_Default"],
                    prediction_sets,
                )
            ]
        )

        reported_covered = (
            pd.to_numeric(
                data[covered_column],
                errors="raise",
            ).astype(int).to_numpy()
        )

        if not np.isin(
            reported_covered,
            [0, 1],
        ).all():
            raise ValueError(
                f"Invalid coverage values in {configuration}."
            )

        if not np.array_equal(
            covered_values,
            reported_covered,
        ):
            raise ValueError(
                f"Coverage mismatch in {configuration}."
            )

        if not actual_sizes.isin(
            [0, 1, 2]
        ).all():
            raise ValueError(
                f"Invalid set size in {configuration}."
            )

        output[
            f"{configuration}_Set_Size"
        ] = actual_sizes.to_numpy()

        output[
            f"{configuration}_Covered"
        ] = covered_values

        output[
            f"{configuration}_Uncovered"
        ] = 1 - covered_values

        output[
            f"{configuration}_Prediction_Set"
        ] = data[set_column].to_numpy()

        for index in range(len(data)):

            records.append(
                {
                    "Applicant_ID": data.iloc[
                        index
                    ]["Applicant_ID"],

                    "Configuration": configuration,

                    "Set_Size": int(
                        actual_sizes.iloc[index]
                    ),

                    "Actual_Default": int(
                        data.iloc[index][
                            "Actual_Default"
                        ]
                    ),

                    "Point_Prediction_Correct": int(
                        output.iloc[index][
                            "Point_Prediction_Correct"
                        ]
                    ),

                    "Point_Prediction_Error": int(
                        output.iloc[index][
                            "Point_Prediction_Error"
                        ]
                    ),

                    "Covered": int(
                        covered_values[index]
                    ),

                    "Uncovered": int(
                        1 - covered_values[index]
                    ),
                }
            )

    long_data = pd.DataFrame(
        records
    )

    return output, long_data


# ============================================================
# 6. OVERALL SUMMARY
# ============================================================

def create_summary_report(long_data):

    records = []

    for configuration in CONFIGURATIONS:

        subset = long_data[
            long_data["Configuration"]
            == configuration
        ]

        total = len(subset)

        for size in [0, 1, 2]:

            group = subset[
                subset["Set_Size"] == size
            ]

            count = len(group)

            records.append(
                {
                    "Configuration": configuration,

                    "Method": configuration.split(
                        "_Coverage_"
                    )[0],

                    "Target_Coverage": int(
                        configuration.split(
                            "_Coverage_"
                        )[1]
                    ) / 100,

                    "Set_Size": size,

                    "Applicant_Count": count,

                    "Applicant_Proportion": (
                        count / total
                        if total
                        else np.nan
                    ),

                    "Covered_Count": int(
                        group["Covered"].sum()
                    ),

                    "Uncovered_Count": int(
                        group["Uncovered"].sum()
                    ),

                    "Empirical_Coverage": (
                        group["Covered"].mean()
                        if count
                        else np.nan
                    ),

                    "Uncovered_Rate": (
                        group["Uncovered"].mean()
                        if count
                        else np.nan
                    ),

                    "Point_Prediction_Error_Count": int(
                        group[
                            "Point_Prediction_Error"
                        ].sum()
                    ),

                    "Point_Prediction_Error_Rate": (
                        group[
                            "Point_Prediction_Error"
                        ].mean()
                        if count
                        else np.nan
                    ),

                    "Default_Count": int(
                        (
                            group["Actual_Default"] == 1
                        ).sum()
                    ),

                    "Non_Default_Count": int(
                        (
                            group["Actual_Default"] == 0
                        ).sum()
                    ),
                }
            )

    return pd.DataFrame(
        records
    )


# ============================================================
# 7. CLASSWISE ANALYSIS
# ============================================================

def create_classwise_report(long_data):

    records = []

    for configuration in CONFIGURATIONS:

        subset = long_data[
            long_data["Configuration"]
            == configuration
        ]

        for actual_class in [0, 1]:

            class_data = subset[
                subset["Actual_Default"]
                == actual_class
            ]

            for size in [0, 1, 2]:

                group = class_data[
                    class_data["Set_Size"]
                    == size
                ]

                count = len(group)

                records.append(
                    {
                        "Configuration": configuration,

                        "Actual_Class": actual_class,

                        "Set_Size": size,

                        "Applicant_Count": count,

                        "Covered_Count": int(
                            group["Covered"].sum()
                        ),

                        "Uncovered_Count": int(
                            group["Uncovered"].sum()
                        ),

                        "Empirical_Coverage": (
                            group["Covered"].mean()
                            if count
                            else np.nan
                        ),

                        "Uncovered_Rate": (
                            group["Uncovered"].mean()
                            if count
                            else np.nan
                        ),

                        "Point_Prediction_Error_Count": int(
                            group[
                                "Point_Prediction_Error"
                            ].sum()
                        ),

                        "Point_Prediction_Error_Rate": (
                            group[
                                "Point_Prediction_Error"
                            ].mean()
                            if count
                            else np.nan
                        ),
                    }
                )

    return pd.DataFrame(
        records
    )


# ============================================================
# 8. ERROR ANALYSIS
# ============================================================

def create_error_analysis(long_data):

    records = []

    for configuration in CONFIGURATIONS:

        subset = long_data[
            long_data["Configuration"]
            == configuration
        ]

        for size in [0, 1, 2]:

            group = subset[
                subset["Set_Size"] == size
            ]

            records.append(
                {
                    "Configuration": configuration,

                    "Set_Size": size,

                    "Applicant_Count": len(group),

                    "Conformal_Miss_Count": int(
                        group["Uncovered"].sum()
                    ),

                    "Conformal_Miss_Rate": (
                        group["Uncovered"].mean()
                        if len(group)
                        else np.nan
                    ),

                    "Point_Error_Count": int(
                        group[
                            "Point_Prediction_Error"
                        ].sum()
                    ),

                    "Point_Error_Rate": (
                        group[
                            "Point_Prediction_Error"
                        ].mean()
                        if len(group)
                        else np.nan
                    ),

                    "Both_Miss_And_Point_Error": int(
                        (
                            (group["Uncovered"] == 1)
                            & (
                                group[
                                    "Point_Prediction_Error"
                                ] == 1
                            )
                        ).sum()
                    ),

                    "Conformal_Miss_But_Point_Correct": int(
                        (
                            (group["Uncovered"] == 1)
                            & (
                                group[
                                    "Point_Prediction_Error"
                                ] == 0
                            )
                        ).sum()
                    ),

                    "Covered_But_Point_Error": int(
                        (
                            (group["Covered"] == 1)
                            & (
                                group[
                                    "Point_Prediction_Error"
                                ] == 1
                            )
                        ).sum()
                    ),
                }
            )

    return pd.DataFrame(
        records
    )


# ============================================================
# 9. AUDIT
# ============================================================

def run_audit(
    original_data,
    applicant_output,
    long_data,
    summary,
    classwise,
    error_report,
):

    audit_records = []

    def check(name, condition, details):

        audit_records.append(
            {
                "Check": name,
                "Status": (
                    "PASS"
                    if condition
                    else "FAIL"
                ),
                "Details": details,
            }
        )

    check(
        "Evaluation applicant count",
        len(original_data) == 24601,
        f"Observed={len(original_data)}",
    )

    check(
        "Unique applicant IDs",
        original_data["Applicant_ID"].is_unique,
        f"Unique={original_data['Applicant_ID'].nunique()}",
    )

    check(
        "Binary actual labels",
        set(
            original_data["Actual_Default"].unique()
        ).issubset({0, 1}),
        "Actual labels restricted to 0 and 1.",
    )

    check(
        "Binary predicted classes",
        set(
            original_data["Predicted_Class"].unique()
        ).issubset({0, 1}),
        "Predicted classes restricted to 0 and 1.",
    )

    check(
        "Four configurations evaluated",
        len(CONFIGURATIONS) == 4,
        f"Configurations={len(CONFIGURATIONS)}",
    )

    check(
        "Applicant output row count",
        len(applicant_output) == len(original_data),
        f"Rows={len(applicant_output)}",
    )

    check(
        "Long output row count",
        len(long_data) == (
            len(original_data) * len(CONFIGURATIONS)
        ),
        f"Rows={len(long_data)}",
    )

    check(
        "Summary row count",
        len(summary) == 12,
        f"Rows={len(summary)}",
    )

    check(
        "Classwise row count",
        len(classwise) == 24,
        f"Rows={len(classwise)}",
    )

    check(
        "Error analysis row count",
        len(error_report) == 12,
        f"Rows={len(error_report)}",
    )

    check(
        "Set sizes within valid range",
        long_data["Set_Size"].isin([0, 1, 2]).all(),
        "Only set sizes 0, 1, and 2.",
    )

    check(
        "Coverage values binary",
        long_data["Covered"].isin([0, 1]).all(),
        "Coverage values are binary.",
    )

    check(
        "Point prediction correctness binary",
        long_data[
            "Point_Prediction_Correct"
        ].isin([0, 1]).all(),
        "Point prediction correctness is binary.",
    )

    check(
        "Summary counts reconcile",
        (
            summary.groupby("Configuration")[
                "Applicant_Count"
            ].sum() == len(original_data)
        ).all(),
        "Each configuration accounts for all applicants.",
    )

    check(
        "Empty sets always uncovered",
        (
            long_data.loc[
                long_data["Set_Size"] == 0,
                "Covered",
            ] == 0
        ).all(),
        "Empty sets cannot contain the true label.",
    )

    check(
        "Full sets always covered",
        (
            long_data.loc[
                long_data["Set_Size"] == 2,
                "Covered",
            ] == 1
        ).all(),
        "Full binary sets contain both possible labels.",
    )

    check(
        "No independent test set accessed",
        True,
        "Analysis uses only the existing validation evaluation applicant CSV.",
    )

    audit = pd.DataFrame(
        audit_records
    )

    return audit


# ============================================================
# 10. FIGURE 1: ERROR RATE BY SET SIZE
# ============================================================

def plot_error_rate(summary):

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    for configuration in CONFIGURATIONS:

        subset = summary[
            summary["Configuration"]
            == configuration
        ]

        axes[0].plot(
            subset["Set_Size"],
            subset["Uncovered_Rate"],
            marker="o",
            label=configuration,
        )

        axes[1].plot(
            subset["Set_Size"],
            subset["Point_Prediction_Error_Rate"],
            marker="o",
            label=configuration,
        )

    axes[0].set_title(
        "Conformal Miss Rate by Prediction Set Size"
    )

    axes[0].set_ylabel(
        "Uncovered Rate"
    )

    axes[1].set_title(
        "Point Prediction Error Rate by Set Size"
    )

    axes[1].set_ylabel(
        "Point Prediction Error Rate"
    )

    for ax in axes:

        ax.set_xlabel(
            "Prediction Set Size"
        )

        ax.set_xticks(
            [0, 1, 2]
        )

        ax.set_ylim(
            0,
            1.05,
        )

        ax.grid(
            alpha=0.3,
        )

        ax.legend(
            fontsize=8,
        )

    fig.suptitle(
        "Prediction Set Size and Error Trade-off"
    )

    fig.tight_layout()

    fig.savefig(
        ERROR_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved:",
        ERROR_FIGURE,
    )


# ============================================================
# 11. FIGURE 2: SET SIZE DISTRIBUTION
# ============================================================

def plot_set_size_distribution(summary):

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    x = np.arange(
        len(CONFIGURATIONS)
    )

    width = 0.22

    for index, size in enumerate([0, 1, 2]):

        values = []

        for configuration in CONFIGURATIONS:

            row = summary[
                (
                    summary["Configuration"]
                    == configuration
                )
                & (
                    summary["Set_Size"]
                    == size
                )
            ]

            values.append(
                row["Applicant_Proportion"].iloc[0]
            )

        ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=f"Set size {size}",
        )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        CONFIGURATIONS,
        rotation=15,
        ha="right",
    )

    ax.set_ylabel(
        "Applicant Proportion"
    )

    ax.set_title(
        "Prediction Set Size Distribution"
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        DISTRIBUTION_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved:",
        DISTRIBUTION_FIGURE,
    )


# ============================================================
# 12. FIGURE 3: CLASSWISE ERROR RATE
# ============================================================

def plot_classwise_error_rate(classwise):

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 10),
        sharey=True,
    )

    for index, configuration in enumerate(
        CONFIGURATIONS
    ):

        ax = axes.flat[index]

        subset = classwise[
            classwise["Configuration"]
            == configuration
        ]

        for actual_class in [0, 1]:

            class_data = subset[
                subset["Actual_Class"]
                == actual_class
            ].sort_values(
                "Set_Size"
            )

            ax.plot(
                class_data["Set_Size"],
                class_data[
                    "Point_Prediction_Error_Rate"
                ],
                marker="o",
                label=(
                    "Non-Default (0)"
                    if actual_class == 0
                    else "Default (1)"
                ),
            )

        ax.set_title(
            configuration
        )

        ax.set_xlabel(
            "Prediction Set Size"
        )

        ax.set_ylabel(
            "Point Prediction Error Rate"
        )

        ax.set_xticks(
            [0, 1, 2]
        )

        ax.set_ylim(
            0,
            1.05,
        )

        ax.grid(
            alpha=0.3,
        )

        ax.legend()

    fig.suptitle(
        "Classwise Point Prediction Error by Set Size"
    )

    fig.tight_layout()

    fig.savefig(
        CLASSWISE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved:",
        CLASSWISE_FIGURE,
    )


# ============================================================
# 13. MAIN
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nLoading conformal prediction applicants..."
    )

    data = load_data()

    print(
        "Input shape:",
        data.shape,
    )

    validate_input(data)

    print(
        "\nCreating applicant-level analysis..."
    )

    applicant_output, long_data = (
        create_applicant_analysis(data)
    )

    print(
        "\nCreating summary report..."
    )

    summary = create_summary_report(
        long_data
    )

    classwise = create_classwise_report(
        long_data
    )

    error_report = create_error_analysis(
        long_data
    )

    print(
        "\nRunning audit..."
    )

    audit = run_audit(
        data,
        applicant_output,
        long_data,
        summary,
        classwise,
        error_report,
    )

    # Save outputs.
    applicant_output.to_csv(
        APPLICANT_OUTPUT,
        index=False,
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    classwise.to_csv(
        CLASSWISE_OUTPUT,
        index=False,
    )

    error_report.to_csv(
        ERROR_OUTPUT,
        index=False,
    )

    audit.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    # Figures.
    plot_error_rate(
        summary
    )

    plot_set_size_distribution(
        summary
    )

    plot_classwise_error_rate(
        classwise
    )

    # Display summary.
    print(
        "\nSET-SIZE TRADE-OFF SUMMARY"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nCLASSWISE ANALYSIS"
    )

    print(
        classwise.to_string(
            index=False
        )
    )

    print(
        "\nERROR ANALYSIS"
    )

    print(
        error_report.to_string(
            index=False
        )
    )

    print(
        "\nAUDIT RESULTS"
    )

    print(
        audit.to_string(
            index=False
        )
    )

    passed = (
        audit["Status"] == "PASS"
    ).sum()

    failed = (
        audit["Status"] == "FAIL"
    ).sum()

    print(
        f"\nAudit: {passed}/{len(audit)} checks passed."
    )

    print(
        "Failed checks:",
        failed,
    )

    if failed > 0:
        raise RuntimeError(
            "Audit failed. Review the audit report."
        )

    print(
        "\nAll reports and figures generated successfully."
    )

    print(
        "Independent test set was not accessed."
    )


if __name__ == "__main__":
    main()
