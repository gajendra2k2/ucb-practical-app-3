# Bank Marketing Classifier Comparison

This project compares four classifiers (logistic regression, k-nearest neighbors, decision tree, and linear SVM) on the Portuguese bank marketing dataset to predict whether a customer will subscribe to a term deposit after a call.

## Repository contents
- `bank_marketing_classifiers.ipynb`: end-to-end notebook with EDA, preprocessing, model training/tuning, results, and findings.
- `data/`: raw CSVs from the UCI Bank Marketing dataset.
- `CRISP-DM-BANK.pdf`: reference paper describing the dataset.

## Quick results
Models were tuned with 5-fold stratified cross-validation optimizing F1 to handle class imbalance (~11% positive rate). Test-set highlights (dropping `duration` to avoid leakage):

| Model | F1 (test) | ROC AUC (test) | Accuracy (test) | Notes |
| --- | --- | --- | --- | --- |
| Decision Tree | 0.47 | 0.79 | 0.84 | Best overall F1 with max_depth=8, min_samples_leaf=10 |
| Logistic Regression | 0.47 | **0.80** | 0.83 | Strong linear baseline with class weights |
| Linear SVM | 0.46 | 0.80 | 0.83 | Similar to logistic, linear margin |
| KNN | 0.40 | 0.75 | 0.90 | High accuracy from majority class, weaker recall |

Baseline (majority-class) accuracy was ~0.89 but with zero recall for subscribers, so F1 was used as the main comparison metric.

## How to run
1. Ensure Python 3.9+ with the required libraries (`pandas`, `seaborn`, `matplotlib`, `scikit-learn`, `nbformat`).
2. Open `bank_marketing_classifiers.ipynb` in Jupyter Lab/Notebook or VS Code.
3. Run all cells to reproduce the analysis; plots are generated inline.

## Key findings
- Economic indicators (`emp.var.rate`, `nr.employed`), prior campaign outcomes (`poutcome_success`), and contact strategy (`contact_cellular`, month/day-of-week) were the strongest signals in the logistic model.
- Students and retirees showed higher-than-average conversion rates; they are good targets for tailored offers.
- Emphasizing recall/F1 is important because missed positives mean lost deposits; accuracy alone overstates performance on the imbalanced data.
