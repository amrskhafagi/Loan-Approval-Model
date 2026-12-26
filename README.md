# Loan Approval Prediction — Machine Learning Model

**Author:** Amr Saber Khafagy
**Programme:** Synent Technologies — Data Science Internship, Task 8 (Machine Learning Model)

## Problem statement

A lender receives more loan applications than its underwriters can review in detail. A model that ranks applications by likelihood of approval lets the team spend its time on the borderline cases and clear the obvious ones quickly.

The target `Loan_Status` is categorical (Y/N), so this is a **classification** problem. Accuracy, precision, recall, F1 and ROC-AUC are the right measures here; RMSE belongs to regression targets where the output is a number.

## Dataset

| Item | Detail |
| --- | --- |
| Source | Loan Prediction dataset (the standard Analytics Vidhya loan dataset) |
| Size | 614 applications, 12 attributes |
| Target | `Loan_Status` — Y (approved) / N (rejected), 68.7% approved |
| Fields | Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area |
| Download | https://raw.githubusercontent.com/Sarangandhi/Loan-Status-Prediction/main/data/Loan_Status_train.csv |

The notebook reads `data/loan_train.csv` if present and falls back to the URL above.

## Approach

1. **Data quality** — missing-value audit (LoanAmount 3.6%, Credit_History 8.1%, Loan_Amount_Term 2.3%), categorical value checks and target balance.
2. **Feature engineering** — household `TotalIncome`, `LoanAmountK`, `EMI` (loan amount over term in months), `BalanceIncome` (income after EMI), `IncomeToLoan`, and log transforms for the two skewed monetary fields.
3. **Exploratory checks that change modelling decisions** — approval rate by credit history, education, property area, and income distribution by outcome.
4. **Feature selection** — ANOVA F-test and random-forest impurity importance, on a matrix built with an encoder and scaler inside a pipeline.
5. **Modelling** — stratified 80/20 split, then four candidates (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) compared with five-fold cross-validation on the training set only.
6. **Tuning** — `GridSearchCV` over tree count, depth, leaf size and feature sampling, scored on ROC-AUC.
7. **Evaluation** — a single pass on the held-out test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curves.
8. **Deployment artefact** — the full pipeline saved with joblib so raw applications can be scored directly.

## Results

| Metric (held-out test set, 123 applications) | Score |
| --- | --- |
| Accuracy | **0.854** |
| Precision | 0.885 |
| Recall (approvals) | **0.906** |
| F1 | 0.895 |
| ROC-AUC | **0.863** |

Cross-validated comparison on the training set:

| Model | Accuracy | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| Random Forest | 0.780 | 0.953 | 0.856 | 0.764 |
| Gradient Boosting | 0.766 | 0.920 | 0.843 | 0.724 |
| Logistic Regression | 0.731 | 0.843 | 0.810 | 0.719 |
| Decision Tree | 0.741 | 0.873 | 0.819 | 0.691 |

The tuned forest scored 0.772 ROC-AUC in cross-validation, so the gap against the 0.863 test score shows how wide the confidence interval is on a test set this small.

## What drives the prediction

- **Credit history dominates**: 80% approval with a clean history against 8% without, and it carries about a third of the model's total importance.
- Income matters less than expected. Household income separates the two classes only weakly, which fits a process where affordability is checked by rule and the model mostly learns credit behaviour.
- **Recall is the metric to optimise for a lender**: a false approval costs a default, a false rejection costs a customer. The threshold table in the notebook shows that trade-off explicitly, and 0.5 is not necessarily the right operating point.

## Limitations

- 614 rows is small for a credit model; 50 missing credit histories and 14 missing terms had to be imputed.
- The data has no repayment history, employment length or existing debt, which a production scorecard would rely on.
- The model is a screening aid, not a credit decision, and should not be used as the sole basis for rejecting an application.

## Files

```
loan_approval_model.ipynb      Full analysis with executed outputs and charts
```

The dataset is not committed here: the notebook downloads it from the source link above on first run. Running the last cells saves `loan_approval_model.joblib` locally.

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn joblib
jupyter notebook loan_approval_model.ipynb
```
