# Credit Risk & Loan Default Prediction

An end-to-end credit risk scoring model built on the Home Credit Default Risk dataset — predicting the probability that a loan applicant will default, with a live interactive dashboard for real-time scoring and SHAP-based explainability.

[![Gradio](https://img.shields.io/badge/Live-Dashboard-blue?style=flat&logo=huggingface)](https://huggingface.co/spaces/Bansi-Kamani/credit-risk-dashboard)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/bansikamani/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/Bansi-Kamani)

---

## Live Dashboard

👉 [Try it here](https://huggingface.co/spaces/Bansi-Kamani/credit-risk-dashboard) — enter applicant details and get an instant default probability score with a SHAP breakdown of exactly which factors drove the decision.

---

## The Problem

Home Credit provides loans to people with little or no credit history — a population that traditional banks often ignore. The challenge is predicting which applicants will repay and which will default, using application data and external credit bureau records.

The dataset has 307,511 loan applications with a default rate of just 8.1% — which means a naive model predicting "everyone repays" would be 92% accurate but completely useless.

---

## What I Built

### Data Cleaning & Feature Engineering
- 67 columns had missing values — dropped columns above 50% missing, imputed numerical with median and categorical with 'Unknown'
- Investigated `DAYS_EMPLOYED = 365,243` — found 55,374 anomalous rows representing retirees/self-employed with a lower default rate (5.4% vs 8.7%). Created a binary flag to preserve this signal rather than discarding the rows
- Applied Winsorisation to cap outliers on continuous features
- Engineered bureau features: `debt_to_credit_ratio`, `active_loan_ratio`, `credit_history_length`

### Feature Selection — WoE & IV
- Calculated Weight of Evidence (WoE) and Information Value (IV) for all features
- Selected features with IV between 0.02 and 0.5
- Excluded `CODE_GENDER` — legally prohibited in credit decisioning regardless of predictive power
- Excluded `NAME_FAMILY_STATUS` — proxy discrimination risk
- Removed `REGION_RATING_CLIENT` — 0.95 correlation with `REGION_RATING_CLIENT_W_CITY`

### Modelling
- Built Logistic Regression as baseline (industry standard scorecard approach)
- Built XGBoost as champion model — captures non-linear relationships
- Applied regularisation (`max_depth=4`, `reg_alpha=0.1`, `reg_lambda=5`) to reduce train/test gap from 0.06 to 0.007
- Used `scale_pos_weight` to handle 8.1% class imbalance
- Integrated 7 credit bureau features — improved AUC by +0.003

### Threshold Optimisation
- Optimised classification threshold using a business cost function
- Missing a defaulter costs 5× more than a false alarm
- Optimal threshold: 0.65 (vs default 0.5) — improves precision from 16% to 24%

### Explainability
- Used SHAP TreeExplainer for individual applicant explanations
- External Credit Scores dominate — flags third-party data concentration risk
- Dashboard shows per-applicant SHAP chart that changes with each input

---

## Results

| | Logistic Regression | XGBoost |
|---|---|---|
| AUC | 0.7412 | **0.7459** |
| Gini | 0.4824 | **0.4917** |
| KS | 0.3521 | **0.3642** |
| Train/Test Gap | -0.0033 | 0.0070 |

### ROC Curve — Model Comparison
[![ROC Curve](charts/roc_curve.png)](https://github.com/Bansi-Kamani/credit-risk-loan-default/blob/main/charts/ROC_Curve_model_comparison.png)

### Class Imbalance
[![Target Distribution](charts/target_distribution.png)](https://github.com/Bansi-Kamani/credit-risk-loan-default/blob/main/charts/Loan_repayment_vs_default_distribution.png)

### Threshold Optimisation
[![Threshold](charts/threshold_optimisation.png)](https://github.com/Bansi-Kamani/credit-risk-loan-default/blob/main/charts/Precision_recall_threshold%20trade%20off.png)

### Feature Importance (SHAP)
[![SHAP Bar](charts/shap_importance.png)](https://github.com/Bansi-Kamani/credit-risk-loan-default/blob/main/charts/SHAP_chart.png)

### Impact Direction (SHAP)
[![SHAP Detailed](charts/shap_detailed.png)](https://github.com/Bansi-Kamani/credit-risk-loan-default/blob/main/charts/Red-Blue_SHAP_graph.png)

---

## Model Governance Notes

- Protected characteristics excluded — gender and family status removed regardless of IV
- Data leakage prevention — WoE maps and scaler fitted on training data only
- Documented assumptions — every imputation, encoding and threshold decision justified
- Concentration risk flagged — heavy reliance on EXT_SOURCE scores noted as third-party dependency risk
- Threshold as business decision — cost ratio explicitly stated and open to challenge

---

## Data

The dataset is publicly available on Kaggle:
👉 [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Download `application_train.csv` and `bureau.csv` and place in the root folder before running the notebook.

---

## Running Locally

```bash
git clone https://github.com/Bansi-Kamani/credit-risk-loan-default.git
cd credit-risk-loan-default
pip install -r requirements.txt
python app.py
```

---

## Built With

Python, XGBoost, scikit-learn, SHAP, Gradio, Hugging Face Spaces

---

*Built for portfolio purposes using publicly available Kaggle data. Not intended for actual credit decisioning.*
