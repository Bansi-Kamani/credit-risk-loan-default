# Credit Risk & Loan Default Prediction

A end-to-end credit risk scoring model built on the Home Credit Default Risk dataset — predicting the probability that a loan applicant will default, with a live interactive dashboard for real-time scoring.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-risk-loan-default-checkyourriskofhomeloandefault.streamlit.app)

---

## Live Dashboard

👉 [Try it here](https://credit-risk-loan-default-checkyourriskofhomeloandefault.streamlit.app) — enter applicant details and get an instant default probability score with a breakdown of exactly which factors drove the decision.

---

## The Problem

Home Credit provides loans to people with little or no credit history — a population that traditional banks often ignore. The challenge is predicting which applicants will repay and which will default, using application data and external credit bureau records.

The dataset has 307,511 loan applications with a default rate of just 8.1% — which means a naive model predicting "everyone repays" would be 92% accurate but completely useless.

---

## What I Did

**Data cleaning** — 67 columns had missing values. Columns with more than 50% missing were dropped. Numerical columns were imputed with median (more robust than mean for skewed financial data), and categorical columns got an 'Unknown' category rather than the mode — because in credit risk, missing data often isn't random. Someone not disclosing their occupation is different from someone who listed "Laborer."

**Outlier investigation** — found that 55,374 rows had DAYS_EMPLOYED = 365,243, which is physically impossible. Rather than dropping them, I investigated and found these applicants actually had a lower default rate (5.4%) than normal employees (8.7%) — suggesting retirees or self-employed individuals with stable income. Created a binary flag to preserve this signal instead of discarding it.

**Feature selection** — used Weight of Evidence (WoE) and Information Value (IV) to objectively select predictive features. Excluded gender despite its IV being within the acceptable range — using gender in credit decisions is legally prohibited. Also excluded family status as a proxy discrimination risk, since income variables already capture the underlying financial signal.

**Bureau data** — aggregated previous loan history from credit bureaus, engineered ratios like debt-to-credit ratio and active loan ratio, and selected 7 bureau features through IV analysis. Raw aggregations like total debt had near-zero IV — the ratios were far more informative.

**Modelling** — built Logistic Regression as a baseline (the traditional credit scorecard approach) and XGBoost as the champion model. XGBoost captures non-linear relationships that Logistic Regression assumes away — for example the relationship between income and default risk isn't linear. Applied regularisation to bring the train/test gap from 0.06 down to 0.007.

**Threshold optimisation** — rather than using the default 0.5 threshold, optimised using a business cost function where missing a real defaulter costs 5× more than a false alarm. Optimal threshold came out at 0.65.

**Explainability** — used SHAP to show exactly why each applicant got their score. The external credit scores dominate — which also flags a model risk concern around third-party data dependency.

---

## Results

| | Logistic Regression | XGBoost |
|---|---|---|
| AUC | 0.7412 | 0.7459 |
| Gini | 0.4824 | 0.4917 |
| KS | 0.3521 | 0.3642 |
| Train/Test Gap | -0.0033 | 0.0070 |

### ROC Curve
![ROC Curve](charts/roc_curve.png)

### Class Imbalance
![Target Distribution](charts/target_distribution.png)

### Threshold Optimisation
![Threshold](charts/threshold_optimisation.png)

### Feature Importance (SHAP)
![SHAP Bar](charts/shap_importance.png)

### Impact Direction (SHAP)
![SHAP Detailed](charts/shap_detailed.png)

---

## A Few Things Worth Noting

The external credit scores (EXT_SOURCE_2 and EXT_SOURCE_3) dominate the model by a significant margin. This is both good and concerning — good because they're strong predictors, concerning because it creates concentration risk around third-party data. If either bureau becomes unavailable or degrades in quality, model performance would drop significantly.

The 0.65 threshold was chosen based on a 5:1 cost assumption — missing a defaulter costs 5× more than rejecting a good applicant. In practice this ratio should be calibrated using actual loss data from the business, not assumed.

Gender was excluded despite having a statistically valid IV of 0.039. Statistical validity doesn't override legal and ethical constraints — this is a core principle of responsible model development.

---

## Running It

```bash
git clone https://github.com/Bansi-Kamani/credit-risk-loan-default.git
cd credit-risk-loan-default
pip install -r requirements.txt
streamlit run app.py
```

---

## Built With

- Python, XGBoost, scikit-learn
- SHAP for explainability
- Streamlit for the dashboard
- Home Credit Default Risk dataset (Kaggle)

---

## Author

**Bansi Kamani**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/bansikamani/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/Bansi-Kamani)

---

*Built for portfolio purposes using publicly available Kaggle data. Not intended for actual credit decisioning.*
