# Exploratory Data Analysis — Credit Risk Prediction

## 1. Dataset Overview
- Total records: 307,511
- Total features: 122
- Target variable: TARGET

## 2. Target Distribution
- TARGET = 0: 282,686 (91.93%)
- TARGET = 1: 24,825 (8.07%)

**Finding:** The dataset has a significant class imbalance.

## 3. Missing Value Analysis
- Columns containing missing values: 67
- Total missing cells: 9,152,465
- COMMONAREA_MEDI has approximately 69.87% missing values.

**Finding:** Missing values require careful preprocessing.

## 4. Numerical Feature Analysis
Features investigated:
- AMT_INCOME_TOTAL
- AMT_CREDIT
- AMT_ANNUITY

**Finding:** Income has extreme values, suggesting potential outliers and a skewed distribution.

## 5. Categorical Feature Analysis
Features investigated:
- Contract type
- Gender
- Income type
- Education
- Family status
- Housing type

**Finding:** Cash loans and house/apartment housing are the most common categories in the selected features.

## 6. Correlation Analysis
Strongest correlations with TARGET among selected numerical features:
- EXT_SOURCE_3: -0.179
- EXT_SOURCE_2: -0.160
- EXT_SOURCE_1: -0.155

**Finding:** External-source scores have the strongest negative linear correlations with TARGET among the selected features.

## 7. Next Steps
- Handle missing values.
- Investigate outliers.
- Perform feature engineering.
- Build baseline classification models.
- Evaluate using precision, recall, F1-score and ROC-AUC.

---
*This analysis is for educational and research purposes, not actual lending decisions.*