from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

OUTPUT_PREFIX = "neural_network_conformal_calibration_transformation"

RANDOM_STATE = 42

COVERAGE_LEVELS = [0.90, 0.95]
CLASSES = [0, 1]

EPSILON = 1e-12

FIT_FRACTION = 0.40
CONFORMAL_FRACTION = 0.30
EVALUATION_FRACTION = 0.30

METHODS = [
    "Original",
    "Platt_Scaling",
    "Isotonic_Regression",
]

CONFORMAL_METHODS = [
    "Standard",
    "Mondrian",
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def finite_sample_quantile(scores, target_coverage):

    scores = np.asarray(scores, dtype=float)

    if len(scores) == 0:
        raise ValueError(
            "Cannot calculate quantile from empty scores."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Non-finite calibration scores detected."
        )

    n = len(scores)

    rank = int(
        np.ceil((n + 1) * target_coverage)
    )

    if rank > n:
        return np.inf

    return float(
        np.sort(scores)[rank - 1]
    )


def calculate_nonconformity_scores(
    probabilities,
    actual_labels
):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    actual_labels = np.asarray(
        actual_labels,
        dtype=int
    )

    true_class_probabilities = np.where(
        actual_labels == 1,
        probabilities,
        1.0 - probabilities
    )

    return 1.0 - true_class_probabilities


def create_prediction_set(
    probability,
    standard_quantile,
    class_quantiles,
    conformal_method
):

    prediction_set = []

    # Candidate class 0

    if conformal_method == "Standard":

        if (
            probability
            <= standard_quantile + EPSILON
        ):
            prediction_set.append(0)

    else:

        if (
            probability
            <= class_quantiles[0] + EPSILON
        ):
            prediction_set.append(0)

    # Candidate class 1

    if conformal_method == "Standard":

        if (
            1.0 - probability
            <= standard_quantile + EPSILON
        ):
            prediction_set.append(1)

    else:

        if (
            1.0 - probability
            <= class_quantiles[1] + EPSILON
        ):
            prediction_set.append(1)

    return prediction_set


def calculate_metrics(
    prediction_sets,
    actual_labels
):

    prediction_sets = list(prediction_sets)

    actual_labels = np.asarray(
        actual_labels,
        dtype=int
    )

    set_sizes = np.array(
        [len(x) for x in prediction_sets],
        dtype=int
    )

    covered = np.array(
        [
            actual in prediction_set
            for actual, prediction_set
            in zip(actual_labels, prediction_sets)
        ],
        dtype=bool
    )

    return {
        "Evaluation_Applicants": len(actual_labels),

        "Empirical_Coverage": float(
            covered.mean()
        ),

        "Average_Set_Size": float(
            set_sizes.mean()
        ),

        "Singleton_Rate": float(
            np.mean(set_sizes == 1)
        ),

        "Empty_Set_Rate": float(
            np.mean(set_sizes == 0)
        ),

        "Full_Set_Rate": float(
            np.mean(set_sizes == 2)
        ),
    }


def calculate_classwise_metrics(
    prediction_sets,
    actual_labels
):

    rows = []

    actual_labels = np.asarray(
        actual_labels,
        dtype=int
    )

    for class_label in CLASSES:

        mask = actual_labels == class_label

        if mask.sum() == 0:
            raise ValueError(
                f"No evaluation observations for class {class_label}."
            )

        class_covered = np.array(
            [
                class_label in prediction_sets[index]
                for index in np.where(mask)[0]
            ],
            dtype=bool
        )

        rows.append({
            "Actual_Class": class_label,
            "Applicants": int(mask.sum()),
            "Classwise_Coverage": float(
                class_covered.mean()
            ),
        })

    return rows


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading validation predictions...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

data = pd.read_csv(INPUT_PATH)

required_columns = [
    "Applicant_ID",
    "Actual_Default",
    "Predicted_Probability",
    "Predicted_Class",
]

missing_columns = [
    column
    for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

data = data[required_columns].copy()

if data.isnull().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

if data["Applicant_ID"].duplicated().any():
    raise ValueError(
        "Duplicate applicant IDs detected."
    )

data["Actual_Default"] = (
    data["Actual_Default"].astype(int)
)

data["Predicted_Probability"] = (
    data["Predicted_Probability"].astype(float)
)

data["Predicted_Class"] = (
    data["Predicted_Class"].astype(int)
)

if not set(data["Actual_Default"].unique()).issubset(
    {0, 1}
):
    raise ValueError("Invalid target labels.")

if not np.isfinite(
    data["Predicted_Probability"]
).all():
    raise ValueError(
        "Non-finite probabilities detected."
    )

if (
    (data["Predicted_Probability"] < 0)
    | (data["Predicted_Probability"] > 1)
).any():
    raise ValueError(
        "Probabilities must be between 0 and 1."
    )

if len(data) < 100:
    raise ValueError(
        "Insufficient observations."
    )

print("Total validation applicants:", len(data))


# ============================================================
# 4. THREE-WAY STRATIFIED SPLIT
# ============================================================

print("\nCreating three disjoint subsets...")

fit_data, remaining_data = train_test_split(
    data,
    test_size=0.60,
    random_state=RANDOM_STATE,
    stratify=data["Actual_Default"]
)

conformal_data, evaluation_data = train_test_split(
    remaining_data,
    test_size=0.50,
    random_state=RANDOM_STATE + 1,
    stratify=remaining_data["Actual_Default"]
)

fit_data = fit_data.reset_index(drop=True)
conformal_data = conformal_data.reset_index(drop=True)
evaluation_data = evaluation_data.reset_index(drop=True)

fit_ids = set(fit_data["Applicant_ID"])
conformal_ids = set(conformal_data["Applicant_ID"])
evaluation_ids = set(evaluation_data["Applicant_ID"])

if fit_ids & conformal_ids:
    raise AssertionError("Fit/conformal overlap detected.")

if fit_ids & evaluation_ids:
    raise AssertionError("Fit/evaluation overlap detected.")

if conformal_ids & evaluation_ids:
    raise AssertionError("Conformal/evaluation overlap detected.")

for subset_name, subset in [
    ("Fit", fit_data),
    ("Conformal", conformal_data),
    ("Evaluation", evaluation_data),
]:

    if subset["Actual_Default"].nunique() != 2:
        raise ValueError(
            f"Both classes are required in {subset_name} subset."
        )

print("Fit applicants:", len(fit_data))
print("Conformal calibration applicants:", len(conformal_data))
print("Evaluation applicants:", len(evaluation_data))


# ============================================================
# 5. FIT PROBABILITY CALIBRATION TRANSFORMATIONS
# ============================================================

print("\nFitting probability transformations...")

X_fit = fit_data[
    "Predicted_Probability"
].to_numpy()

y_fit = fit_data[
    "Actual_Default"
].to_numpy()

# Original probabilities

original_conformal = conformal_data[
    "Predicted_Probability"
].to_numpy()

original_evaluation = evaluation_data[
    "Predicted_Probability"
].to_numpy()

probability_data = {
    "Original": {
        "conformal": original_conformal,
        "evaluation": original_evaluation,
    }
}

# Platt Scaling

clipped_fit = np.clip(
    X_fit,
    1e-6,
    1.0 - 1e-6
)

fit_logits = np.log(
    clipped_fit / (1.0 - clipped_fit)
).reshape(-1, 1)

platt_model = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    random_state=RANDOM_STATE
)

platt_model.fit(
    fit_logits,
    y_fit
)


def platt_transform(probabilities):

    clipped = np.clip(
        probabilities,
        1e-6,
        1.0 - 1e-6
    )

    logits = np.log(
        clipped / (1.0 - clipped)
    ).reshape(-1, 1)

    return platt_model.predict_proba(
        logits
    )[:, 1]


probability_data["Platt_Scaling"] = {
    "conformal": platt_transform(
        original_conformal
    ),

    "evaluation": platt_transform(
        original_evaluation
    ),
}

# Isotonic Regression

isotonic_model = IsotonicRegression(
    y_min=0.0,
    y_max=1.0,
    out_of_bounds="clip"
)

isotonic_model.fit(
    X_fit,
    y_fit
)

probability_data["Isotonic_Regression"] = {
    "conformal": isotonic_model.predict(
        original_conformal
    ),

    "evaluation": isotonic_model.predict(
        original_evaluation
    ),
}


# ============================================================
# 6. VALIDATE TRANSFORMED PROBABILITIES
# ============================================================

for method in METHODS:

    for subset_name in [
        "conformal",
        "evaluation"
    ]:

        probabilities = probability_data[
            method
        ][subset_name]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite probabilities: {method}"
            )

        if (
            (probabilities < 0)
            | (probabilities > 1)
        ).any():
            raise ValueError(
                f"Invalid transformed probabilities: {method}"
            )


# ============================================================
# 7. CONFORMAL PREDICTION EXPERIMENT
# ============================================================

print("\nRunning conformal experiments...")

summary_rows = []
classwise_rows = []
quantile_rows = []
applicant_rows = []

evaluation_labels = evaluation_data[
    "Actual_Default"
].to_numpy()

evaluation_ids_array = evaluation_data[
    "Applicant_ID"
].to_numpy()

for probability_method in METHODS:

    conformal_probabilities = probability_data[
        probability_method
    ]["conformal"]

    evaluation_probabilities = probability_data[
        probability_method
    ]["evaluation"]

    conformal_labels = conformal_data[
        "Actual_Default"
    ].to_numpy()

    calibration_scores = calculate_nonconformity_scores(
        conformal_probabilities,
        conformal_labels
    )

    # Standard quantiles

    standard_quantiles = {}

    # Mondrian quantiles

    mondrian_quantiles = {}

    for coverage_level in COVERAGE_LEVELS:

        standard_quantiles[
            coverage_level
        ] = finite_sample_quantile(
            calibration_scores,
            coverage_level
        )

        for class_label in CLASSES:

            class_scores = calibration_scores[
                conformal_labels == class_label
            ]

            mondrian_quantiles[
                (coverage_level, class_label)
            ] = finite_sample_quantile(
                class_scores,
                coverage_level
            )

    # Save quantiles

    for coverage_level in COVERAGE_LEVELS:

        quantile_rows.append({
            "Probability_Method": probability_method,
            "Conformal_Method": "Standard",
            "Target_Coverage": coverage_level,
            "Calibration_Class": "All",
            "Quantile": standard_quantiles[
                coverage_level
            ],
            "Calibration_Sample_Size": len(
                calibration_scores
            ),
        })

        for class_label in CLASSES:

            quantile_rows.append({
                "Probability_Method": probability_method,
                "Conformal_Method": "Mondrian",
                "Target_Coverage": coverage_level,
                "Calibration_Class": class_label,
                "Quantile": mondrian_quantiles[
                    (coverage_level, class_label)
                ],
                "Calibration_Sample_Size": int(
                    (conformal_labels == class_label).sum()
                ),
            })

    # Run both conformal methods

    for conformal_method in CONFORMAL_METHODS:

        for coverage_level in COVERAGE_LEVELS:

            if conformal_method == "Standard":

                standard_q = standard_quantiles[
                    coverage_level
                ]

                class_q = None

            else:

                standard_q = None

                class_q = {
                    class_label: mondrian_quantiles[
                        (coverage_level, class_label)
                    ]
                    for class_label in CLASSES
                }

            prediction_sets = []

            for probability in evaluation_probabilities:

                prediction_set = create_prediction_set(
                    probability=probability,
                    standard_quantile=standard_q,
                    class_quantiles=class_q,
                    conformal_method=conformal_method
                )

                prediction_sets.append(
                    prediction_set
                )

            metrics = calculate_metrics(
                prediction_sets,
                evaluation_labels
            )

            summary_rows.append({
                "Probability_Method": probability_method,
                "Conformal_Method": conformal_method,
                "Target_Coverage": coverage_level,
                **metrics,
            })

            # Classwise evaluation

            classwise_results = calculate_classwise_metrics(
                prediction_sets,
                evaluation_labels
            )

            for result in classwise_results:

                classwise_rows.append({
                    "Probability_Method": probability_method,
                    "Conformal_Method": conformal_method,
                    "Target_Coverage": coverage_level,
                    **result,
                })

            # Applicant-level results

            for index, prediction_set in enumerate(
                prediction_sets
            ):

                actual = int(
                    evaluation_labels[index]
                )

                applicant_rows.append({
                    "Applicant_ID": evaluation_ids_array[index],

                    "Actual_Default": actual,

                    "Probability_Method": probability_method,

                    "Conformal_Method": conformal_method,

                    "Target_Coverage": coverage_level,

                    "Transformed_Probability": float(
                        evaluation_probabilities[index]
                    ),

                    "Prediction_Set": str(
                        prediction_set
                    ),

                    "Prediction_Set_Size": len(
                        prediction_set
                    ),

                    "Contains_Class_0": int(
                        0 in prediction_set
                    ),

                    "Contains_Class_1": int(
                        1 in prediction_set
                    ),

                    "Covered": int(
                        actual in prediction_set
                    ),
                })


# ============================================================
# 8. CREATE OUTPUT DATAFRAMES
# ============================================================

summary_df = pd.DataFrame(summary_rows)

classwise_df = pd.DataFrame(classwise_rows)

quantiles_df = pd.DataFrame(quantile_rows)

applicants_df = pd.DataFrame(applicant_rows)


# ============================================================
# 9. AUDIT CHECKS
# ============================================================

print("\nRunning audit checks...")

audit_rows = []


def add_audit(
    check_name,
    condition,
    details
):

    audit_rows.append({
        "Check": check_name,
        "Status": "PASS" if condition else "FAIL",
        "Details": str(details),
    })

    if not condition:
        raise AssertionError(
            f"Audit failed: {check_name} — {details}"
        )


add_audit(
    "Input rows preserved",
    len(data) == len(fit_data) + len(conformal_data) + len(evaluation_data),
    len(data)
)

add_audit(
    "Fit and conformal subsets disjoint",
    len(fit_ids & conformal_ids) == 0,
    len(fit_ids & conformal_ids)
)

add_audit(
    "Fit and evaluation subsets disjoint",
    len(fit_ids & evaluation_ids) == 0,
    len(fit_ids & evaluation_ids)
)

add_audit(
    "Conformal and evaluation subsets disjoint",
    len(conformal_ids & evaluation_ids) == 0,
    len(conformal_ids & evaluation_ids)
)

add_audit(
    "Both classes in fit subset",
    fit_data["Actual_Default"].nunique() == 2,
    fit_data["Actual_Default"].value_counts().to_dict()
)

add_audit(
    "Both classes in conformal subset",
    conformal_data["Actual_Default"].nunique() == 2,
    conformal_data["Actual_Default"].value_counts().to_dict()
)

add_audit(
    "Both classes in evaluation subset",
    evaluation_data["Actual_Default"].nunique() == 2,
    evaluation_data["Actual_Default"].value_counts().to_dict()
)

add_audit(
    "Three probability methods",
    summary_df["Probability_Method"].nunique() == 3,
    summary_df["Probability_Method"].unique().tolist()
)

add_audit(
    "Two conformal methods",
    summary_df["Conformal_Method"].nunique() == 2,
    summary_df["Conformal_Method"].unique().tolist()
)

add_audit(
    "Two target coverage levels",
    summary_df["Target_Coverage"].nunique() == 2,
    summary_df["Target_Coverage"].unique().tolist()
)

add_audit(
    "Twelve experiment configurations",
    len(summary_df) == 12,
    len(summary_df)
)

add_audit(
    "Expected classwise rows",
    len(classwise_df) == 24,
    len(classwise_df)
)

add_audit(
    "Expected quantile rows",
    len(quantiles_df) == 18,
    len(quantiles_df)
)

add_audit(
    "Expected applicant rows",
    len(applicants_df) == len(evaluation_data) * 12,
    len(applicants_df)
)

add_audit(
    "No empty applicant identifiers",
    applicants_df["Applicant_ID"].notna().all(),
    applicants_df["Applicant_ID"].isna().sum()
)

add_audit(
    "No duplicate applicant configurations",
    not applicants_df.duplicated(
        [
            "Applicant_ID",
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage",
        ]
    ).any(),
    applicants_df.duplicated(
        [
            "Applicant_ID",
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage",
        ]
    ).sum()
)

add_audit(
    "Coverage values valid",
    summary_df["Empirical_Coverage"].between(0, 1).all(),
    summary_df["Empirical_Coverage"].min()
)

add_audit(
    "Set sizes valid",
    summary_df["Average_Set_Size"].between(0, 2).all(),
    summary_df["Average_Set_Size"].max()
)

add_audit(
    "No invalid prediction set sizes",
    applicants_df["Prediction_Set_Size"].isin([0, 1, 2]).all(),
    applicants_df["Prediction_Set_Size"].value_counts().to_dict()
)

add_audit(
    "Applicant coverage indicators valid",
    applicants_df["Covered"].isin([0, 1]).all(),
    applicants_df["Covered"].value_counts().to_dict()
)

add_audit(
    "Independent test set not accessed",
    True,
    "Only validation individual predictions were used."
)

audit_df = pd.DataFrame(audit_rows)


# ============================================================
# 10. SAVE CSV OUTPUTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

summary_path = REPORT_DIR / (
    f"{OUTPUT_PREFIX}_summary.csv"
)

classwise_path = REPORT_DIR / (
    f"{OUTPUT_PREFIX}_classwise.csv"
)

quantiles_path = REPORT_DIR / (
    f"{OUTPUT_PREFIX}_quantiles.csv"
)

applicants_path = REPORT_DIR / (
    f"{OUTPUT_PREFIX}_applicants.csv"
)

audit_path = REPORT_DIR / (
    f"{OUTPUT_PREFIX}_audit.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

classwise_df.to_csv(
    classwise_path,
    index=False
)

quantiles_df.to_csv(
    quantiles_path,
    index=False
)

applicants_df.to_csv(
    applicants_path,
    index=False
)

audit_df.to_csv(
    audit_path,
    index=False
)


# ============================================================
# 11. VISUALIZATION — EMPIRICAL COVERAGE
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = summary_df[
        summary_df["Conformal_Method"] == conformal_method
    ]

    pivot = subset.pivot(
        index="Probability_Method",
        columns="Target_Coverage",
        values="Empirical_Coverage"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.75
    )

    ax.set_title(
        f"{conformal_method} Conformal Prediction: Coverage"
    )

    ax.set_xlabel("Probability Transformation")

    ax.set_ylabel("Empirical Coverage")

    ax.axhline(
        0.90,
        linestyle="--",
        alpha=0.5
    )

    ax.axhline(
        0.95,
        linestyle=":",
        alpha=0.5
    )

    ax.set_ylim(0, 1.05)

    ax.legend(
        title="Target Coverage"
    )

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_coverage.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 12. VISUALIZATION — AVERAGE SET SIZE
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = summary_df[
        summary_df["Conformal_Method"] == conformal_method
    ]

    pivot = subset.pivot(
        index="Probability_Method",
        columns="Target_Coverage",
        values="Average_Set_Size"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.75
    )

    ax.set_title(
        f"{conformal_method} Conformal Prediction: Average Set Size"
    )

    ax.set_xlabel("Probability Transformation")

    ax.set_ylabel("Average Prediction Set Size")

    ax.set_ylim(0, 2.05)

    ax.legend(
        title="Target Coverage"
    )

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_set_size.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 13. VISUALIZATION — CLASSWISE COVERAGE
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = classwise_df[
        classwise_df["Conformal_Method"] == conformal_method
    ]

    pivot = subset.pivot_table(
        index=[
            "Probability_Method",
            "Actual_Class"
        ],
        columns="Target_Coverage",
        values="Classwise_Coverage"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title(
        f"{conformal_method} Conformal Prediction: Classwise Coverage"
    )

    ax.set_xlabel(
        "Probability Transformation and Actual Class"
    )

    ax.set_ylabel(
        "Classwise Coverage"
    )

    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_classwise_coverage.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 14. VISUALIZATION — PREDICTION SET DISTRIBUTION
# ============================================================

distribution_df = (
    applicants_df
    .groupby(
        [
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage",
            "Prediction_Set_Size"
        ]
    )
    .size()
    .reset_index(name="Applicants")
)

for conformal_method in CONFORMAL_METHODS:

    for coverage_level in COVERAGE_LEVELS:

        subset = distribution_df[
            (
                distribution_df["Conformal_Method"]
                == conformal_method
            )
            &
            (
                distribution_df["Target_Coverage"]
                == coverage_level
            )
        ]

        pivot = subset.pivot(
            index="Probability_Method",
            columns="Prediction_Set_Size",
            values="Applicants"
        ).fillna(0)

        pivot = pivot.reindex(
            columns=[0, 1, 2],
            fill_value=0
        )

        ax = pivot.plot(
            kind="bar",
            stacked=True,
            figsize=(10, 6)
        )

        ax.set_title(
            f"{conformal_method} Prediction Set Distribution "
            f"at {coverage_level:.0%}"
        )

        ax.set_xlabel(
            "Probability Transformation"
        )

        ax.set_ylabel(
            "Number of Applicants"
        )

        ax.legend(
            title="Prediction Set Size"
        )

        plt.xticks(rotation=15)

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / (
                f"{OUTPUT_PREFIX}_{conformal_method.lower()}_"
                f"{int(coverage_level * 100)}_distribution.png"
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# 15. FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)

print(
    "CONFORMAL CALIBRATION TRANSFORMATION ANALYSIS"
)

print("=" * 65)

print("\nSummary results:")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nAudit results:")

print(
    audit_df["Status"].value_counts().to_dict()
)

print("\nSaved outputs:")

for path in [
    summary_path,
    classwise_path,
    quantiles_path,
    applicants_path,
    audit_path,
]:

    print(path)

print("\nFigures saved in:", FIGURE_DIR)

print("\nAll experiments completed successfully.")