# Random Forest Hyperparameter Tuning Analysis

## Objective
Analyze the performance of different Random Forest hyperparameter configurations.

## Evaluation Method
- Dataset: Home Credit Default Risk
- Validation: Stratified 80/20 train-validation split
- Ranking metric: ROC-AUC

## Configuration Comparison

| Rank | Configuration | Trees | Max Depth | Min Samples Leaf | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 100 | 12 | 50 | 0.7062 | 0.1634 | 0.6409 | 0.2605 | 0.7377 |
| 2 | 2 | 50 | 12 | 50 | 0.7016 | 0.1614 | 0.6425 | 0.2580 | 0.7354 |
| 3 | 1 | 50 | 8 | 100 | 0.6754 | 0.1526 | 0.6636 | 0.2482 | 0.7304 |

## Best Configuration
- Configuration: 3
- Number of trees: 100
- Maximum depth: 12
- Minimum samples per leaf: 50
- ROC-AUC: 0.7377
- F1 Score: 0.2605

## Findings
- Configuration 3 achieved the highest ROC-AUC and F1-score.
- Increasing the number of trees from 50 to 100 improved ROC-AUC in the tested configurations.
- Recall decreased slightly between configurations 2 and 3.
- Accuracy alone is not sufficient for evaluating this imbalanced classification problem.

## Conclusion
Configuration 3 performed best among the tested configurations based on ROC-AUC. However, its recall and precision indicate that further improvements are needed. This result does not establish it as the best possible Random Forest configuration.

Only three configurations were evaluated; broader tuning may identify better hyperparameters.