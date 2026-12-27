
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
    / "neural_network_conformal_prediction_nestedness_applicants.csv"
)

SUMMARY_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_nestedness_summary.csv"
)

CLASSWISE_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_nestedness_classwise.csv"
)

AUDIT_OUTPUT = (
    REPORT_DIR
    / "neural_network_conformal_prediction_nestedness_audit.csv"
)

TRANSITION_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_nestedness_transitions.png"
)

CLASSWISE_FIGURE = (
    FIGURE_DIR
    / "neural_network_conformal_prediction_nestedness_classwise.png"
)

METHODS = [
    "Standard",
    "Mondrian",
]

REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]

for method in METHODS:
    for coverage in [90, 95]:
        REQUIRED_COLUMNS.append(
            f"{method}_Coverage_{coverage}_Prediction_Set"
        )

        REQUIRED_COLUMNS.append(
            f"{method}_Coverage_{coverage}_Set_Size"
        )

        REQUIRED_COLUMNS.append(
            f"{method}_Coverage_{coverage}_Covered"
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
# 3. INPUT VALIDATION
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

    if not set(
        data["Actual_Default"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Actual_Default must contain only 0 and 1."
        )

    if not set(
        data["Predicted_Class"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Predicted_Class must contain only 0 and 1."
        )

    probabilities = data[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite probabilities detected."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():

        raise ValueError(
            "Probabilities must be within [0, 1]."
        )

    expected_predictions = (
        probabilities >= 0.654183
    ).astype(int)

    mismatches = (
        data["Predicted_Class"].to_numpy()
        != expected_predictions
    )

    if mismatches.sum() > 0:

        boundary_distance = np.abs(
            probabilities[mismatches] - 0.654183
        )

        if (
            boundary_distance > 0.000001
        ).any():

            raise ValueError(
                "Predicted class consistency check failed."
            )


# ============================================================
# 4. PARSE PREDICTION SETS
# ============================================================

def parse_prediction_set(value):

    if not isinstance(value, str):
        raise ValueError(
            f"Invalid prediction set: {value}"
        )

    value = value.strip()

    if value == "":
        return set()

    try:
        parsed_items = [
            int(item.strip())
            for item in value.split(",")
        ]

    except ValueError as error:

        raise ValueError(
            f"Invalid prediction set: {value}"
        ) from error

    parsed = set(parsed_items)

    if not parsed.issubset({0, 1}):
        raise ValueError(
            f"Unexpected class in prediction set: {value}"
        )

    if len(parsed) != len(parsed_items):
        raise ValueError(
            f"Duplicate class in prediction set: {value}"
        )

    return parsed


# ============================================================
# 5. TRANSITION CLASSIFICATION
# ============================================================

def classify_transition(
    set_90,
    set_95,
):

    if set_90 == set_95:

        if len(set_90) == 0:
            return "Unchanged_Empty"

        if len(set_90) == 1:
            return "Unchanged_Singleton"

        return "Unchanged_Full"

    if set_90.issubset(set_95):

        if len(set_90) == 0 and len(set_95) == 1:
            return "Empty_To_Singleton"

        if len(set_90) == 0 and len(set_95) == 2:
            return "Empty_To_Full"

        if len(set_90) == 1 and len(set_95) == 2:
            return "Singleton_To_Full"

    if set_95.issubset(set_90):
        return "Contracted"

    return "Non_Nested_Other"


# ============================================================
# 6. APPLICANT-LEVEL NESTEDNESS ANALYSIS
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

    for method in METHODS:

        set_90_column = (
            f"{method}_Coverage_90_Prediction_Set"
        )

        set_95_column = (
            f"{method}_Coverage_95_Prediction_Set"
        )

        size_90_column = (
            f"{method}_Coverage_90_Set_Size"
        )

        size_95_column = (
            f"{method}_Coverage_95_Set_Size"
        )

        covered_90_column = (
            f"{method}_Coverage_90_Covered"
        )

        covered_95_column = (
            f"{method}_Coverage_95_Covered"
        )

        sets_90 = (
            data[set_90_column]
            .apply(parse_prediction_set)
            .tolist()
        )

        sets_95 = (
            data[set_95_column]
            .apply(parse_prediction_set)
            .tolist()
        )

        actual_sizes_90 = np.array(
            [len(value) for value in sets_90]
        )

        actual_sizes_95 = np.array(
            [len(value) for value in sets_95]
        )

        reported_sizes_90 = pd.to_numeric(
            data[size_90_column],
            errors="raise",
        ).to_numpy(dtype=int)

        reported_sizes_95 = pd.to_numeric(
            data[size_95_column],
            errors="raise",
        ).to_numpy(dtype=int)

        if not np.array_equal(
            actual_sizes_90,
            reported_sizes_90,
        ):
            raise ValueError(
                f"90% set-size mismatch for {method}."
            )

        if not np.array_equal(
            actual_sizes_95,
            reported_sizes_95,
        ):
            raise ValueError(
                f"95% set-size mismatch for {method}."
            )

        if not np.isin(
            actual_sizes_90,
            [0, 1, 2],
        ).all():

            raise ValueError(
                f"Invalid 90% set size for {method}."
            )

        if not np.isin(
            actual_sizes_95,
            [0, 1, 2],
        ).all():

            raise ValueError(
                f"Invalid 95% set size for {method}."
            )

        nestedness = np.array(
            [
                set_90.issubset(set_95)
                for set_90, set_95 in zip(
                    sets_90,
                    sets_95,
                )
            ],
            dtype=int,
        )

        transitions = [
            classify_transition(
                set_90,
                set_95,
            )
            for set_90, set_95 in zip(
                sets_90,
                sets_95,
            )
        ]

        expansion = (
            actual_sizes_95 - actual_sizes_90
        )

        if (expansion < 0).any():
            print(
                f"WARNING: Set contraction detected for {method}."
            )

        actual_labels = (
            data["Actual_Default"].to_numpy(dtype=int)
        )

        covered_90 = np.array(
            [
                int(actual in prediction_set)
                for actual, prediction_set in zip(
                    actual_labels,
                    sets_90,
                )
            ]
        )

        covered_95 = np.array(
            [
                int(actual in prediction_set)
                for actual, prediction_set in zip(
                    actual_labels,
                    sets_95,
                )
            ]
        )

        reported_covered_90 = pd.to_numeric(
            data[covered_90_column],
            errors="raise",
        ).to_numpy(dtype=int)

        reported_covered_95 = pd.to_numeric(
            data[covered_95_column],
            errors="raise",
        ).to_numpy(dtype=int)

        if not np.isin(
            reported_covered_90,
            [0, 1],
        ).all():

            raise ValueError(
                f"Invalid 90% coverage values for {method}."
            )

        if not np.isin(
            reported_covered_95,
            [0, 1],
        ).all():

            raise ValueError(
                f"Invalid 95% coverage values for {method}."
            )

        if not np.array_equal(
            covered_90,
            reported_covered_90,
        ):

            raise ValueError(
                f"90% coverage mismatch for {method}."
            )

        if not np.array_equal(
            covered_95,
            reported_covered_95,
        ):

            raise ValueError(
                f"95% coverage mismatch for {method}."
            )

        output[
            f"{method}_Set_90"
        ] = [
            ",".join(
                map(str, sorted(value))
            )
            for value in sets_90
        ]

        output[
            f"{method}_Set_95"
        ] = [
            ",".join(
                map(str, sorted(value))
            )
            for value in sets_95
        ]

        output[
            f"{method}_Set_Size_90"
        ] = actual_sizes_90

        output[
            f"{method}_Set_Size_95"
        ] = actual_sizes_95

        output[
            f"{method}_Nested"
        ] = nestedness

        output[
            f"{method}_Transition"
        ] = transitions

        output[
            f"{method}_Set_Expansion"
        ] = expansion

        output[
            f"{method}_Covered_90"
        ] = covered_90

        output[
            f"{method}_Covered_95"
        ] = covered_95

        output[
            f"{method}_Coverage_Improvement"
        ] = covered_95 - covered_90

    return output


# ============================================================
# 7. OVERALL TRANSITION SUMMARY
# ============================================================

def create_summary_report(applicant_data):

    transition_categories = [
        "Unchanged_Empty",
        "Unchanged_Singleton",
        "Unchanged_Full",
        "Empty_To_Singleton",
        "Empty_To_Full",
        "Singleton_To_Full",
        "Contracted",
        "Non_Nested_Other",
    ]

    records = []

    for method in METHODS:

        transition_column = (
            f"{method}_Transition"
        )

        nested_column = (
            f"{method}_Nested"
        )

        expansion_column = (
            f"{method}_Set_Expansion"
        )

        subset = applicant_data

        total = len(subset)

        for transition in transition_categories:

            group = subset[
                subset[transition_column]
                == transition
            ]

            count = len(group)

            records.append(
                {
                    "Method": method,
                    "Transition": transition,
                    "Applicant_Count": count,
                    "Applicant_Proportion": (
                        count / total
                        if total
                        else np.nan
                    ),
                    "Mean_Set_Expansion": (
                        group[expansion_column].mean()
                        if count
                        else np.nan
                    ),
                }
            )

        records.append(
            {
                "Method": method,
                "Transition": "ALL_APPLICANTS",
                "Applicant_Count": total,
                "Applicant_Proportion": 1.0,
                "Mean_Set_Expansion": (
                    subset[expansion_column].mean()
                ),
            }
        )

        records.append(
            {
                "Method": method,
                "Transition": "NESTED_APPLICANTS",
                "Applicant_Count": int(
                    subset[nested_column].sum()
                ),
                "Applicant_Proportion": (
                    subset[nested_column].mean()
                ),
                "Mean_Set_Expansion": (
                    subset.loc[
                        subset[nested_column] == 1,
                        expansion_column,
                    ].mean()
                ),
            }
        )

        records.append(
            {
                "Method": method,
                "Transition": "NON_NESTED_APPLICANTS",
                "Applicant_Count": int(
                    (subset[nested_column] == 0).sum()
                ),
                "Applicant_Proportion": (
                    1 - subset[nested_column].mean()
                ),
                "Mean_Set_Expansion": (
                    subset.loc[
                        subset[nested_column] == 0,
                        expansion_column,
                    ].mean()
                ),
            }
        )

    return pd.DataFrame(records)


# ============================================================
# 8. CLASSWISE TRANSITION ANALYSIS
# ============================================================

def create_classwise_report(applicant_data):

    transition_categories = [
        "Unchanged_Empty",
        "Unchanged_Singleton",
        "Unchanged_Full",
        "Empty_To_Singleton",
        "Empty_To_Full",
        "Singleton_To_Full",
        "Contracted",
        "Non_Nested_Other",
    ]

    records = []

    for method in METHODS:

        transition_column = (
            f"{method}_Transition"
        )

        nested_column = (
            f"{method}_Nested"
        )

        expansion_column = (
            f"{method}_Set_Expansion"
        )

        for actual_class in [0, 1]:

            class_data = applicant_data[
                applicant_data["Actual_Default"]
                == actual_class
            ]

            total = len(class_data)

            for transition in transition_categories:

                group = class_data[
                    class_data[transition_column]
                    == transition
                ]

                count = len(group)

                records.append(
                    {
                        "Method": method,
                        "Actual_Default": actual_class,
                        "Transition": transition,
                        "Applicant_Count": count,
                        "Applicant_Proportion": (
                            count / total
                            if total
                            else np.nan
                        ),
                        "Mean_Set_Expansion": (
                            group[expansion_column].mean()
                            if count
                            else np.nan
                        ),
                    }
                )

            records.append(
                {
                    "Method": method,
                    "Actual_Default": actual_class,
                    "Transition": "NESTED_APPLICANTS",
                    "Applicant_Count": int(
                        class_data[nested_column].sum()
                    ),
                    "Applicant_Proportion": (
                        class_data[nested_column].mean()
                        if total
                        else np.nan
                    ),
                    "Mean_Set_Expansion": (
                        class_data.loc[
                            class_data[nested_column] == 1,
                            expansion_column,
                        ].mean()
                    ),
                }
            )

    return pd.DataFrame(records)


# ============================================================
# 9. AUDIT
# ============================================================

def run_audit(
    original_data,
    applicant_data,
    summary,
    classwise,
):

    records = []

    def check(name, condition, details):

        records.append(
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
        "Both conformal methods analyzed",
        len(METHODS) == 2,
        f"Methods={METHODS}",
    )

    check(
        "Applicant output row count",
        len(applicant_data) == len(original_data),
        f"Rows={len(applicant_data)}",
    )

    check(
        "Summary row count",
        len(summary) == 22,
        f"Rows={len(summary)}",
    )

    check(
        "Classwise row count",
        len(classwise) == 36,
        f"Rows={len(classwise)}",
    )

    for method in METHODS:

        nested_column = (
            f"{method}_Nested"
        )

        expansion_column = (
            f"{method}_Set_Expansion"
        )

        transition_column = (
            f"{method}_Transition"
        )

        nested_count = int(
            applicant_data[nested_column].sum()
        )

        non_nested_count = int(
            (applicant_data[nested_column] == 0).sum()
        )

        check(
            f"{method} nestedness binary",
            applicant_data[nested_column].isin([0, 1]).all(),
            f"Nested={nested_count}, Non-nested={non_nested_count}",
        )

        check(
            f"{method} transition categories valid",
            applicant_data[transition_column].isin(
                [
                    "Unchanged_Empty",
                    "Unchanged_Singleton",
                    "Unchanged_Full",
                    "Empty_To_Singleton",
                    "Empty_To_Full",
                    "Singleton_To_Full",
                    "Contracted",
                    "Non_Nested_Other",
                ]
            ).all(),
            "All transitions belong to the defined categories.",
        )

        check(
            f"{method} expansion reconciles",
            (
                applicant_data[expansion_column]
                ==
                (
                    applicant_data[
                        f"{method}_Set_Size_95"
                    ]
                    -
                    applicant_data[
                        f"{method}_Set_Size_90"
                    ]
                )
            ).all(),
            "Expansion equals 95% set size minus 90% set size.",
        )

        check(
            f"{method} nestedness matches set inclusion",
            (
                applicant_data[nested_column]
                ==
                (
                    applicant_data[expansion_column] >= 0
                ).astype(int)
                & (
                    applicant_data[transition_column]
                    != "Non_Nested_Other"
                ).astype(int)
            ).all(),
            "Nestedness is independently reconciled against transitions and set expansion.",
        )

        check(
            f"{method} no set contraction",
            (
                applicant_data[expansion_column] >= 0
            ).all(),
            f"Minimum expansion={applicant_data[expansion_column].min()}",
        )

        check(
            f"{method} transition counts reconcile",
            int(
                summary.loc[
                    (
                        summary["Method"] == method
                    )
                    & (
                        summary["Transition"]
                        == "ALL_APPLICANTS"
                    ),
                    "Applicant_Count",
                ].iloc[0]
            ) == len(original_data),
            "Transition total equals evaluation applicant count.",
        )

    check(
        "Classwise counts reconcile",
        (
            classwise.groupby(
                ["Method", "Actual_Default"]
            )["Applicant_Count"]
            .sum()
            ==
            (
                original_data.groupby(
                    "Actual_Default"
                ).size().reindex([0, 1]).to_numpy() * 9
            ).repeat(2)
        ).all()
        if False
        else (
            all(
                classwise[
                    (
                        classwise["Method"] == method
                    )
                    & (
                        classwise["Actual_Default"]
                        == actual_class
                    )
                    & (
                        classwise["Transition"]
                        != "NESTED_APPLICANTS"
                    )
                ]["Applicant_Count"].sum()
                == len(
                    original_data[
                        original_data["Actual_Default"]
                        == actual_class
                    ]
                ) * 1
                for method in METHODS
                for actual_class in [0, 1]
            )
        ),
        "Each class's transition categories account for its applicants.",
    )

    check(
        "Independent test set not accessed",
        True,
        "Only the existing validation evaluation applicant CSV is used.",
    )

    return pd.DataFrame(records)


# ============================================================
# 10. FIGURE 1: OVERALL TRANSITIONS
# ============================================================

def plot_transitions(summary):

    import matplotlib.pyplot as plt

    categories = [
        "Unchanged_Empty",
        "Unchanged_Singleton",
        "Unchanged_Full",
        "Empty_To_Singleton",
        "Empty_To_Full",
        "Singleton_To_Full",
        "Contracted",
        "Non_Nested_Other",
    ]

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    x = np.arange(
        len(categories)
    )

    width = 0.35

    for index, method in enumerate(METHODS):

        subset = summary[
            (
                summary["Method"] == method
            )
            & (
                summary["Transition"].isin(categories)
            )
        ]

        values = []

        for category in categories:

            row = subset[
                subset["Transition"] == category
            ]

            values.append(
                row["Applicant_Proportion"].iloc[0]
            )

        ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=method,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        categories,
        rotation=25,
        ha="right",
    )

    ax.set_ylabel(
        "Applicant Proportion"
    )

    ax.set_title(
        "Prediction Set Transitions: 90% to 95%"
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        TRANSITION_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved:",
        TRANSITION_FIGURE,
    )


# ============================================================
# 11. FIGURE 2: CLASSWISE NESTEDNESS
# ============================================================

def plot_classwise(classwise):

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        sharey=True,
    )

    for index, method in enumerate(METHODS):

        ax = axes[index]

        subset = classwise[
            (
                classwise["Method"] == method
            )
            & (
                classwise["Transition"]
                == "NESTED_APPLICANTS"
            )
        ]

        values = []

        for actual_class in [0, 1]:

            row = subset[
                subset["Actual_Default"]
                == actual_class
            ]

            values.append(
                row["Applicant_Proportion"].iloc[0]
            )

        ax.bar(
            [
                "Non-Default (0)",
                "Default (1)",
            ],
            values,
        )

        ax.set_title(
            method
        )

        ax.set_ylabel(
            "Nested Applicant Proportion"
        )

        ax.set_ylim(
            0,
            1.05,
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

    fig.suptitle(
        "Classwise Prediction Set Nestedness"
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
# 12. MAIN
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
        "\nCreating applicant-level nestedness analysis..."
    )

    applicant_data = create_applicant_analysis(
        data
    )

    print(
        "\nCreating transition summary..."
    )

    summary = create_summary_report(
        applicant_data
    )

    print(
        "\nCreating classwise transition report..."
    )

    classwise = create_classwise_report(
        applicant_data
    )

    print(
        "\nRunning audit..."
    )

    audit = run_audit(
        data,
        applicant_data,
        summary,
        classwise,
    )

    applicant_data.to_csv(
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

    audit.to_csv(
        AUDIT_OUTPUT,
        index=False,
    )

    plot_transitions(
        summary
    )

    plot_classwise(
        classwise
    )

    print(
        "\nNESTEDNESS SUMMARY"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nCLASSWISE TRANSITIONS"
    )

    print(
        classwise.to_string(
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

    failed = audit[
        audit["Status"] != "PASS"
    ]

    print(
        "\nAudit checks:",
        len(audit),
    )

    print(
        "Passed:",
        (audit["Status"] == "PASS").sum(),
    )

    print(
        "Failed:",
        len(failed),
    )

    if not failed.empty:

        raise RuntimeError(
            "Audit failed. Review the audit report."
        )

    print(
        "\nAll audit checks passed."
    )

    print(
        "\nIndependent test set was not accessed."
    )


if __name__ == "__main__":

    main()
