
# Exploratory Data Analysis (EDA)
## Home Credit Default Risk Prediction

## 1. Project Overview

The objective of this project is to analyze applicant information and identify patterns associated with loan repayment difficulties.

The analysis uses the Home Credit Default Risk dataset.

### Dataset Summary

- Total records: 307,511
- Total features: 122
- Target variable: TARGET
- Target 0: No payment difficulties
- Target 1: Payment difficulties

## 2. Target Distribution and Class Imbalance

| Target | Applicants | Percentage |
|---|---:|---:|
| 0 - No Difficulties | 282,686 | 91.93% |
| 1 - Difficulties | 24,825 | 8.07% |

- Class imbalance ratio: 11.39:1

**Finding:**

The dataset has significant class imbalance. A model that predicts every applicant as having no payment difficulties could achieve high accuracy while failing to identify risky applicants.

**Recommendation:**

Evaluate models using precision, recall, F1-score, ROC-AUC and the confusion matrix rather than accuracy alone.

## 3. Missing Value Analysis

- Columns containing missing values: 67
- Total missing cells: 9,152,465
- COMMONAREA_MEDI has approximately 69.87% missing values.

**Finding:**

Several features contain substantial missing data.

**Recommendation:**

- Investigate missing-value patterns.
- Consider median imputation for numerical features.
- Consider most-frequent or explicit missing-category handling for categorical features.
- Evaluate whether features with extremely high missing percentages should be retained.

## 4. Numerical Feature Analysis

Features investigated:

- AMT_INCOME_TOTAL
- AMT_CREDIT
- AMT_ANNUITY

### Skewness

| Feature | Skewness |
|---|---:|
| AMT_INCOME_TOTAL | 391.56 |
| AMT_CREDIT | 1.23 |
| AMT_ANNUITY | 1.58 |

### Outlier Analysis

| Feature | Outlier Count | Percentage |
|---|---:|---:|
| AMT_INCOME_TOTAL | 14,035 | 4.56% |
| AMT_CREDIT | 6,562 | 2.13% |
| AMT_ANNUITY | 7,504 | 2.44% |

**Finding:**

AMT_INCOME_TOTAL has extremely high positive skewness. All three financial features contain observations outside their IQR-based outlier boundaries.

**Recommendation:**

Investigate extreme values and consider transformations such as log1p where appropriate. Do not automatically remove outliers because they may represent legitimate applicants.

## 5. Categorical Feature Analysis

Features investigated:

- NAME_CONTRACT_TYPE
- CODE_GENDER
- NAME_INCOME_TYPE
- NAME_EDUCATION_TYPE
- NAME_FAMILY_STATUS
- NAME_HOUSING_TYPE

### Selected Findings

| Category | Payment Difficulty Rate |
|---|---:|
| Cash loans | 8.35% |
| Revolving loans | 5.48% |
| Male applicants | 10.14% |
| Female applicants | 7.00% |
| Working applicants | 9.59% |
| Rented apartment | 12.31% |
| House / apartment | 7.80% |

**Finding:**

Different categorical groups show different observed payment difficulty rates. Some categories have very few applicants, making their rates less reliable.

**Recommendation:**

- Encode categorical features before model training.
- Investigate rare categories.
- Avoid drawing conclusions from very small groups.
- Use appropriate validation when selecting encoding strategies.

## 6. Correlation Analysis

Strongest correlations with TARGET:

| Feature | Correlation |
|---|---:|
| EXT_SOURCE_3 | -0.179 |
| EXT_SOURCE_2 | -0.160 |
| EXT_SOURCE_1 | -0.155 |
| DAYS_BIRTH | 0.078 |
| DAYS_ID_PUBLISH | 0.051 |

**Finding:**

External-source scores have the strongest negative linear correlations with TARGET among the selected numerical features.

Correlation indicates association, not causation. Weak correlation does not necessarily mean a feature has no predictive value.

## 7. Generated Analysis Reports

The following visualizations and analysis files were generated:

### Dataset and Target Analysis
- missing_values.png
- target_distribution.png

### Numerical Analysis
- amt_income_total_distribution.png
- amt_credit_distribution.png
- amt_annuity_distribution.png
- amt_income_total_boxplot.png
- amt_credit_boxplot.png
- amt_annuity_boxplot.png

### Categorical Analysis
- categorical_analysis.csv
- Category distribution charts
- Payment difficulty rate charts

### Correlation Analysis
- correlation_heatmap.png
- target_correlations.csv
- correlation_matrix.csv

## 8. Next Steps

1. Perform data preprocessing.
2. Handle missing values.
3. Investigate and transform skewed numerical features.
4. Encode categorical variables.
5. Perform feature engineering.
6. Split the dataset into training and validation sets.
7. Train baseline classification models.
8. Evaluate models using appropriate classification metrics.
9. Investigate class imbalance handling techniques.
10. Compare model performance.

## 9. Conclusion

Exploratory Data Analysis identified significant class imbalance, missing values, skewed financial features, categorical differences and correlations between selected numerical features and the target variable.

These findings provide a foundation for the next stage: data preprocessing and machine learning model development.

---

**Disclaimer:** This project is for educational and research purposes. Its findings should not be used as the sole basis for real-world lending decisions.
