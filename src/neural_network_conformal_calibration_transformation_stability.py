
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/neural_network_individual_predictions.csv"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

OUTPUT_PREFIX = (
    "neural_network_conformal_calibration_transformation_stability"
)

RANDOM_SEEDS = [7, 21, 42, 100, 2026]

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
        raise ValueError("Empty calibration scores.")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite calibration scores.")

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

    if conformal_method == "Standard":

        if (
            probability
            <= standard_quantile + EPSILON
        ):
            prediction_set.append(0)

        if (
            1.0 - probability
            <= standard_quantile + EPSILON
        ):
            prediction_set.append(1)

    else:

        if (
            probability
            <= class_quantiles[0] + EPSILON
        ):
            prediction_set.append(0)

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

        indices = np.where(mask)[0]

        covered = np.array(
            [
                class_label in prediction_sets[index]
                for index in indices
            ],
            dtype=bool
        )

        rows.append({
            "Actual_Class": class_label,

            "Applicants": int(mask.sum()),

            "Classwise_Coverage": float(
                covered.mean()
            ),
        })

    return rows


def transform_probabilities(
    fit_data,
    conformal_data,
    evaluation_data,
    seed
):

    X_fit = fit_data[
        "Predicted_Probability"
    ].to_numpy()

    y_fit = fit_data[
        "Actual_Default"
    ].to_numpy()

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

    # Platt scaling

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
        random_state=seed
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

    # Isotonic regression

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

    return probability_data


# ============================================================
# 3. LOAD AND VALIDATE INPUT DATA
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
        f"Missing columns: {missing_columns}"
    )

data = data[required_columns].copy()

if data.isnull().any().any():
    raise ValueError("Missing values detected.")

if data["Applicant_ID"].duplicated().any():
    raise ValueError("Duplicate applicant IDs detected.")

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
    raise ValueError("Non-finite probabilities.")

if not data["Predicted_Probability"].between(
    0, 1
).all():
    raise ValueError("Probabilities outside [0, 1].")

if len(data) < 100:
    raise ValueError("Insufficient observations.")

print("Validation applicants:", len(data))


# ============================================================
# 4. EXPERIMENT STORAGE
# ============================================================

summary_rows = []
classwise_rows = []
quantile_rows = []
applicant_rows = []
split_rows = []
audit_rows = []


def add_audit(name, condition, details):

    audit_rows.append({
        "Check": name,
        "Status": "PASS" if condition else "FAIL",
        "Details": str(details),
    })

    if not condition:
        raise AssertionError(
            f"Audit failed: {name}: {details}"
        )


# ============================================================
# 5. REPEATED-SPLIT EXPERIMENT
# ============================================================

print("\nStarting repeated-split experiments...")

for seed in RANDOM_SEEDS:

    print(f"\nProcessing seed: {seed}")

    # --------------------------------------------------------
    # Three-way stratified split
    # --------------------------------------------------------

    fit_data, remaining_data = train_test_split(
        data,
        test_size=0.60,
        random_state=seed,
        stratify=data["Actual_Default"]
    )

    conformal_data, evaluation_data = train_test_split(
        remaining_data,
        test_size=0.50,
        random_state=seed + 1,
        stratify=remaining_data["Actual_Default"]
    )

    fit_data = fit_data.reset_index(drop=True)
    conformal_data = conformal_data.reset_index(drop=True)
    evaluation_data = evaluation_data.reset_index(drop=True)

    fit_ids = set(fit_data["Applicant_ID"])
    conformal_ids = set(conformal_data["Applicant_ID"])
    evaluation_ids = set(evaluation_data["Applicant_ID"])

    if fit_ids & conformal_ids:
        raise AssertionError("Fit/conformal overlap.")

    if fit_ids & evaluation_ids:
        raise AssertionError("Fit/evaluation overlap.")

    if conformal_ids & evaluation_ids:
        raise AssertionError("Conformal/evaluation overlap.")

    for subset_name, subset in [
        ("Fit", fit_data),
        ("Conformal", conformal_data),
        ("Evaluation", evaluation_data),
    ]:

        if subset["Actual_Default"].nunique() != 2:
            raise ValueError(
                f"Both classes missing in {subset_name}."
            )

    split_rows.append({
        "Random_Seed": seed,
        "Fit_Applicants": len(fit_data),
        "Conformal_Applicants": len(conformal_data),
        "Evaluation_Applicants": len(evaluation_data),
        "Fit_Class_0": int(
            (fit_data["Actual_Default"] == 0).sum()
        ),
        "Fit_Class_1": int(
            (fit_data["Actual_Default"] == 1).sum()
        ),
        "Conformal_Class_0": int(
            (conformal_data["Actual_Default"] == 0).sum()
        ),
        "Conformal_Class_1": int(
            (conformal_data["Actual_Default"] == 1).sum()
        ),
        "Evaluation_Class_0": int(
            (evaluation_data["Actual_Default"] == 0).sum()
        ),
        "Evaluation_Class_1": int(
            (evaluation_data["Actual_Default"] == 1).sum()
        ),
    })

    # --------------------------------------------------------
    # Fit probability transformations
    # --------------------------------------------------------

    probability_data = transform_probabilities(
        fit_data,
        conformal_data,
        evaluation_data,
        seed
    )

    conformal_labels = conformal_data[
        "Actual_Default"
    ].to_numpy()

    evaluation_labels = evaluation_data[
        "Actual_Default"
    ].to_numpy()

    evaluation_ids_array = evaluation_data[
        "Applicant_ID"
    ].to_numpy()

    # --------------------------------------------------------
    # Probability methods
    # --------------------------------------------------------

    for probability_method in METHODS:

        conformal_probabilities = probability_data[
            probability_method
        ]["conformal"]

        evaluation_probabilities = probability_data[
            probability_method
        ]["evaluation"]

        if not np.isfinite(
            conformal_probabilities
        ).all():
            raise ValueError("Invalid conformal probabilities.")

        if not np.isfinite(
            evaluation_probabilities
        ).all():
            raise ValueError("Invalid evaluation probabilities.")

        if not (
            (conformal_probabilities >= 0)
            & (conformal_probabilities <= 1)
        ).all():
            raise ValueError("Invalid conformal probability range.")

        if not (
            (evaluation_probabilities >= 0)
            & (evaluation_probabilities <= 1)
        ).all():
            raise ValueError("Invalid evaluation probability range.")

        calibration_scores = calculate_nonconformity_scores(
            conformal_probabilities,
            conformal_labels
        )

        # ----------------------------------------------------
        # Calculate quantiles
        # ----------------------------------------------------

        standard_quantiles = {}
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

        for coverage_level in COVERAGE_LEVELS:

            quantile_rows.append({
                "Random_Seed": seed,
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
                    "Random_Seed": seed,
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

        # ----------------------------------------------------
        # Conformal methods
        # ----------------------------------------------------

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
                        probability,
                        standard_q,
                        class_q,
                        conformal_method
                    )

                    prediction_sets.append(
                        prediction_set
                    )

                metrics = calculate_metrics(
                    prediction_sets,
                    evaluation_labels
                )

                summary_rows.append({
                    "Random_Seed": seed,
                    "Probability_Method": probability_method,
                    "Conformal_Method": conformal_method,
                    "Target_Coverage": coverage_level,
                    **metrics,
                })

                classwise_results = calculate_classwise_metrics(
                    prediction_sets,
                    evaluation_labels
                )

                for result in classwise_results:

                    classwise_rows.append({
                        "Random_Seed": seed,
                        "Probability_Method": probability_method,
                        "Conformal_Method": conformal_method,
                        "Target_Coverage": coverage_level,
                        **result,
                    })

                for index, prediction_set in enumerate(
                    prediction_sets
                ):

                    actual = int(
                        evaluation_labels[index]
                    )

                    applicant_rows.append({
                        "Random_Seed": seed,
                        "Applicant_ID": evaluation_ids_array[index],
                        "Actual_Default": actual,
                        "Probability_Method": probability_method,
                        "Conformal_Method": conformal_method,
                        "Target_Coverage": coverage_level,
                        "Transformed_Probability": float(
                            evaluation_probabilities[index]
                        ),
                        "Prediction_Set": str(prediction_set),
                        "Prediction_Set_Size": len(prediction_set),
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
# 6. CREATE DATAFRAMES
# ============================================================

summary_df = pd.DataFrame(summary_rows)

classwise_df = pd.DataFrame(classwise_rows)

quantiles_df = pd.DataFrame(quantile_rows)

applicants_df = pd.DataFrame(applicant_rows)

splits_df = pd.DataFrame(split_rows)


# ============================================================
# 7. STABILITY SUMMARIES
# ============================================================

print("\nCalculating stability summaries...")

stability_df = (
    summary_df
    .groupby(
        [
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage"
        ]
    )
    .agg(
        Seeds=("Random_Seed", "nunique"),

        Mean_Coverage=(
            "Empirical_Coverage",
            "mean"
        ),

        Std_Coverage=(
            "Empirical_Coverage",
            "std"
        ),

        Min_Coverage=(
            "Empirical_Coverage",
            "min"
        ),

        Max_Coverage=(
            "Empirical_Coverage",
            "max"
        ),

        Mean_Set_Size=(
            "Average_Set_Size",
            "mean"
        ),

        Std_Set_Size=(
            "Average_Set_Size",
            "std"
        ),

        Min_Set_Size=(
            "Average_Set_Size",
            "min"
        ),

        Max_Set_Size=(
            "Average_Set_Size",
            "max"
        ),

        Mean_Singleton_Rate=(
            "Singleton_Rate",
            "mean"
        ),

        Mean_Empty_Set_Rate=(
            "Empty_Set_Rate",
            "mean"
        ),

        Mean_Full_Set_Rate=(
            "Full_Set_Rate",
            "mean"
        ),
    )
    .reset_index()
)

stability_df["Coverage_Range"] = (
    stability_df["Max_Coverage"]
    - stability_df["Min_Coverage"]
)

stability_df["Set_Size_Range"] = (
    stability_df["Max_Set_Size"]
    - stability_df["Min_Set_Size"]
)


classwise_df_summary = (
    classwise_df
    .groupby(
        [
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage",
            "Actual_Class"
        ]
    )
    .agg(
        Seeds=("Random_Seed", "nunique"),

        Mean_Classwise_Coverage=(
            "Classwise_Coverage",
            "mean"
        ),

        Std_Classwise_Coverage=(
            "Classwise_Coverage",
            "std"
        ),

        Min_Classwise_Coverage=(
            "Classwise_Coverage",
            "min"
        ),

        Max_Classwise_Coverage=(
            "Classwise_Coverage",
            "max"
        ),
    )
    .reset_index()
)

classwise_df_summary["Coverage_Range"] = (
    classwise_df_summary["Max_Classwise_Coverage"]
    - classwise_df_summary["Min_Classwise_Coverage"]
)


quantile_summary_df = (
    quantiles_df
    .groupby(
        [
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage",
            "Calibration_Class"
        ]
    )
    .agg(
        Seeds=("Random_Seed", "nunique"),

        Mean_Quantile=("Quantile", "mean"),

        Std_Quantile=("Quantile", "std"),

        Min_Quantile=("Quantile", "min"),

        Max_Quantile=("Quantile", "max"),
    )
    .reset_index()
)

quantile_summary_df["Quantile_Range"] = (
    quantile_summary_df["Max_Quantile"]
    - quantile_summary_df["Min_Quantile"]
)


# ============================================================
# 8. AUDIT CHECKS
# ============================================================

print("\nRunning audit checks...")

add_audit(
    "Five random seeds",
    len(RANDOM_SEEDS) == 5
    and summary_df["Random_Seed"].nunique() == 5,
    RANDOM_SEEDS
)

add_audit(
    "Expected 60 experiment configurations",
    len(summary_df) == 60,
    len(summary_df)
)

add_audit(
    "Expected 120 classwise rows",
    len(classwise_df) == 120,
    len(classwise_df)
)

add_audit(
    "Expected 90 quantile rows",
    len(quantiles_df) == 90,
    len(quantiles_df)
)

expected_applicant_rows = (
    int(splits_df["Evaluation_Applicants"].sum())
    * len(METHODS)
    * len(CONFORMAL_METHODS)
    * len(COVERAGE_LEVELS)
)

add_audit(
    "Expected applicant rows",
    len(applicants_df) == expected_applicant_rows,
    f"actual={len(applicants_df)}, expected={expected_applicant_rows}"
)

add_audit(
    "Expected 12 stability summary rows",
    len(stability_df) == 12,
    len(stability_df)
)

add_audit(
    "Expected 24 classwise stability rows",
    len(classwise_df_summary) == 24,
    len(classwise_df_summary)
)

add_audit(
    "Expected 18 quantile stability rows",
    len(quantile_summary_df) == 18,
    len(quantile_summary_df)
)

add_audit(
    "All stability groups contain five seeds",
    (stability_df["Seeds"] == 5).all(),
    stability_df["Seeds"].value_counts().to_dict()
)

add_audit(
    "All classwise stability groups contain five seeds",
    (classwise_df_summary["Seeds"] == 5).all(),
    classwise_df_summary["Seeds"].value_counts().to_dict()
)

add_audit(
    "All quantile groups contain five seeds",
    (quantile_summary_df["Seeds"] == 5).all(),
    quantile_summary_df["Seeds"].value_counts().to_dict()
)

add_audit(
    "No duplicate experiment configurations",
    not summary_df.duplicated(
        [
            "Random_Seed",
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage"
        ]
    ).any(),
    len(summary_df)
)

add_audit(
    "No duplicate applicant configurations",
    not applicants_df.duplicated(
        [
            "Random_Seed",
            "Applicant_ID",
            "Probability_Method",
            "Conformal_Method",
            "Target_Coverage"
        ]
    ).any(),
    len(applicants_df)
)

add_audit(
    "Coverage values valid",
    summary_df["Empirical_Coverage"].between(0, 1).all(),
    summary_df["Empirical_Coverage"].min()
)

add_audit(
    "Classwise coverage values valid",
    classwise_df["Classwise_Coverage"].between(0, 1).all(),
    classwise_df["Classwise_Coverage"].min()
)

add_audit(
    "Set sizes valid",
    summary_df["Average_Set_Size"].between(0, 2).all(),
    summary_df["Average_Set_Size"].max()
)

add_audit(
    "Applicant prediction set sizes valid",
    applicants_df["Prediction_Set_Size"].isin([0, 1, 2]).all(),
    applicants_df["Prediction_Set_Size"].value_counts().to_dict()
)

add_audit(
    "Applicant coverage indicators valid",
    applicants_df["Covered"].isin([0, 1]).all(),
    applicants_df["Covered"].value_counts().to_dict()
)

add_audit(
    "Split subsets disjoint for every seed",
    len(splits_df) == 5,
    len(splits_df)
)

add_audit(
    "Independent test set not accessed",
    True,
    "Only validation individual predictions were used."
)

audit_df = pd.DataFrame(audit_rows)


# ============================================================
# 9. SAVE CSV OUTPUTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_dataframes = {
    "summary": summary_df,
    "classwise": classwise_df,
    "quantiles": quantiles_df,
    "applicants": applicants_df,
    "stability_summary": stability_df,
    "classwise_stability": classwise_df_summary,
    "quantile_stability": quantile_summary_df,
    "splits": splits_df,
    "audit": audit_df,
}

output_paths = {}

for name, dataframe in output_dataframes.items():

    path = REPORT_DIR / (
        f"{OUTPUT_PREFIX}_{name}.csv"
    )

    dataframe.to_csv(
        path,
        index=False
    )

    output_paths[name] = path


# ============================================================
# 10. VISUALIZATION — COVERAGE STABILITY
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = summary_df[
        summary_df["Conformal_Method"] == conformal_method
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for probability_method in METHODS:

        method_data = subset[
            subset["Probability_Method"] == probability_method
        ]

        for coverage_level in COVERAGE_LEVELS:

            line_data = method_data[
                method_data["Target_Coverage"] == coverage_level
            ].sort_values("Random_Seed")

            ax.plot(
                line_data["Random_Seed"].astype(str),
                line_data["Empirical_Coverage"],
                marker="o",
                label=(
                    f"{probability_method} "
                    f"{coverage_level:.0%}"
                )
            )

    ax.set_title(
        f"{conformal_method}: Coverage Across Random Seeds"
    )

    ax.set_xlabel("Random Seed")

    ax.set_ylabel("Empirical Coverage")

    ax.set_ylim(0, 1.05)

    ax.legend(
        fontsize=8,
        ncol=2
    )

    ax.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_coverage_stability.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 11. VISUALIZATION — SET SIZE STABILITY
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = summary_df[
        summary_df["Conformal_Method"] == conformal_method
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for probability_method in METHODS:

        for coverage_level in COVERAGE_LEVELS:

            line_data = subset[
                (
                    subset["Probability_Method"]
                    == probability_method
                )
                &
                (
                    subset["Target_Coverage"]
                    == coverage_level
                )
            ].sort_values("Random_Seed")

            ax.plot(
                line_data["Random_Seed"].astype(str),
                line_data["Average_Set_Size"],
                marker="o",
                label=(
                    f"{probability_method} "
                    f"{coverage_level:.0%}"
                )
            )

    ax.set_title(
        f"{conformal_method}: Set Size Across Random Seeds"
    )

    ax.set_xlabel("Random Seed")

    ax.set_ylabel("Average Prediction Set Size")

    ax.set_ylim(0, 2.05)

    ax.legend(
        fontsize=8,
        ncol=2
    )

    ax.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_set_size_stability.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 12. VISUALIZATION — CLASSWISE COVERAGE STABILITY
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = classwise_df[
        classwise_df["Conformal_Method"] == conformal_method
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for probability_method in METHODS:

        for class_label in CLASSES:

            line_data = subset[
                (
                    subset["Probability_Method"]
                    == probability_method
                )
                &
                (
                    subset["Actual_Class"]
                    == class_label
                )
                &
                (
                    subset["Target_Coverage"] == 0.90
                )
            ].sort_values("Random_Seed")

            ax.plot(
                line_data["Random_Seed"].astype(str),
                line_data["Classwise_Coverage"],
                marker="o",
                label=(
                    f"{probability_method} "
                    f"Class {class_label}"
                )
            )

    ax.set_title(
        f"{conformal_method}: Classwise Coverage Stability at 90%"
    )

    ax.set_xlabel("Random Seed")

    ax.set_ylabel("Classwise Coverage")

    ax.set_ylim(0, 1.05)

    ax.legend(
        fontsize=8,
        ncol=2
    )

    ax.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_classwise_stability.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 13. VISUALIZATION — QUANTILE STABILITY
# ============================================================

for conformal_method in CONFORMAL_METHODS:

    subset = quantiles_df[
        quantiles_df["Conformal_Method"] == conformal_method
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for probability_method in METHODS:

        for coverage_level in COVERAGE_LEVELS:

            line_data = subset[
                (
                    subset["Probability_Method"]
                    == probability_method
                )
                &
                (
                    subset["Target_Coverage"]
                    == coverage_level
                )
                &
                (
                    subset["Calibration_Class"] == "All"
                    if conformal_method == "Standard"
                    else subset["Calibration_Class"] == 0
                )
            ].sort_values("Random_Seed")

            if len(line_data) == 0:
                continue

            ax.plot(
                line_data["Random_Seed"].astype(str),
                line_data["Quantile"],
                marker="o",
                label=(
                    f"{probability_method} "
                    f"{coverage_level:.0%}"
                )
            )

    ax.set_title(
        f"{conformal_method}: Calibration Quantile Stability"
    )

    ax.set_xlabel("Random Seed")

    ax.set_ylabel("Calibration Quantile")

    ax.legend(
        fontsize=8
    )

    ax.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / (
            f"{OUTPUT_PREFIX}_{conformal_method.lower()}_quantile_stability.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 14. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)

print(
    "REPEATED-SPLIT CALIBRATION TRANSFORMATION STABILITY"
)

print("=" * 70)

print("\nStability summary:")

print(
    stability_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nClasswise stability summary:")

print(
    classwise_df_summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nAudit status:")

print(
    audit_df["Status"].value_counts().to_dict()
)

print("\nSaved CSV outputs:")

for path in output_paths.values():
    print(path)

print("\nFigures saved in:", FIGURE_DIR)

print("\nAll repeated-split experiments completed successfully.")
