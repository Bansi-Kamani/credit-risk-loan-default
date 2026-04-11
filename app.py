import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("credit_risk_model.joblib")

@st.cache_resource
def load_explainer():
    return joblib.load("shap_explainer.joblib")

components = load_model()
explainer = load_explainer()
model = components["model"]
features = components["features"]
threshold = components["threshold"]
performance = components["performance"]

st.title("🏦 Credit Risk Scoring Dashboard")
st.markdown("*Powered by XGBoost with SHAP Explainability*")
st.markdown("*For educational purposes only — built on Home Credit Default Risk dataset (Kaggle)*")

st.subheader("Model Performance")
col1, col2, col3 = st.columns(3)
col1.metric("AUC", f"{performance['auc']:.4f}")
col2.metric("Gini", f"{performance['gini']:.4f}")
col3.metric("KS Statistic", f"{performance['ks']:.4f}")

st.divider()

st.sidebar.header("Applicant Details")
st.sidebar.markdown("*Enter applicant information below*")

ext_source_2 = st.sidebar.slider(
    "External Credit Score 2 (0=Poor, 1=Excellent)",
    0.0, 1.0, 0.5, 0.01
)
ext_source_3 = st.sidebar.slider(
    "External Credit Score 3 (0=Poor, 1=Excellent)",
    0.0, 1.0, 0.5, 0.01
)
days_employed = st.sidebar.number_input(
    "Years with Current Employer",
    0, 55, 3
)
st.sidebar.caption(
    "How long has the applicant worked at their current employer?"
)
age = st.sidebar.number_input(
    "Applicant Age (years)",
    20, 70, 35
)
amt_credit = st.sidebar.number_input(
    "Loan Amount Requested (₹)",
    45000, 4050000, 500000, step=10000
)
amt_annuity = st.sidebar.number_input(
    "Monthly Loan Repayment (₹)",
    1615, 258025, 25000, step=500
)
amt_goods_price = st.sidebar.number_input(
    "Value of Goods Being Purchased (₹)",
    40500, 4050000, 450000, step=10000
)
debt_ratio = st.sidebar.slider(
    "Current Debt as % of Total Credit (0=No Debt, 1=Fully Indebted)",
    0.0, 1.0, 0.3, 0.01
)
active_loans = st.sidebar.number_input(
    "Number of Active Loans at Other Banks",
    0, 20, 2
)
months_since_last_loan = st.sidebar.number_input(
    "Months Since Last Loan Application",
    0, 120, 6
)

days_employed_model = -abs(days_employed * 365)
days_birth_model = -abs(age * 365)
recent_credit_model = -abs(months_since_last_loan * 30)

feature_labels = {
    "EXT_SOURCE_2": "External Credit Score 2",
    "EXT_SOURCE_3": "External Credit Score 3",
    "DAYS_EMPLOYED": "Years with Current Employer",
    "DAYS_BIRTH": "Applicant Age",
    "AMT_CREDIT": "Loan Amount Requested",
    "AMT_ANNUITY": "Monthly Loan Repayment",
    "AMT_GOODS_PRICE": "Value of Goods Being Purchased",
    "debt_to_credit_ratio": "Current Debt as % of Total Credit",
    "active_loans": "Active Loans at Other Banks",
    "recent_credit": "Months Since Last Loan Application",
    "NAME_EDUCATION_TYPE": "Education Level",
    "ORGANIZATION_TYPE": "Organisation Type",
    "OCCUPATION_TYPE": "Occupation Type",
    "NAME_INCOME_TYPE": "Income Type",
    "EMERGENCYSTATE_MODE": "Emergency State",
    "REGION_RATING_CLIENT_W_CITY": "Region Risk Rating",
    "DAYS_REGISTRATION": "Years Since Registration",
    "DAYS_ID_PUBLISH": "Years Since ID Issued",
    "DAYS_LAST_PHONE_CHANGE": "Years Since Phone Change",
    "REGION_POPULATION_RELATIVE": "Region Population",
    "TOTALAREA_MODE": "Property Area",
    "oldest_credit": "Age of Oldest Credit",
    "closed_loans": "Closed Loans",
    "credit_history_length": "Credit History Length",
    "active_loan_ratio": "Active Loan Ratio",
    "IS_EMPLOYED_ANOMALY": "Employment Status Flag"
}

if st.sidebar.button("Assess Default Risk"):

    input_data = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    input_map = {
        "EXT_SOURCE_2": ext_source_2,
        "EXT_SOURCE_3": ext_source_3,
        "DAYS_EMPLOYED": days_employed_model,
        "DAYS_BIRTH": days_birth_model,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "AMT_GOODS_PRICE": amt_goods_price,
        "debt_to_credit_ratio": debt_ratio,
        "active_loans": active_loans,
        "recent_credit": recent_credit_model
    }

    for col, val in input_map.items():
        if col in input_data.columns:
            input_data[col] = val

    proba = model.predict_proba(input_data)[0][1]
    prediction = "HIGH RISK 🔴" if proba >= threshold else "LOW RISK 🟢"

    st.subheader("Risk Assessment Result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Default Probability", f"{proba:.1%}")
    col2.metric("Risk Decision", prediction)
    col3.metric("Decision Threshold", f"{threshold:.0%}")

    st.progress(float(proba))

    if proba >= threshold:
        st.error(
            "⚠️ This applicant shows elevated default risk. "
            "Further investigation recommended."
        )
    else:
        st.success(
            "✅ This applicant shows low default risk. "
            "Application looks favourable."
        )

    st.subheader("What Drove This Decision?")
    st.markdown(
        "The chart below shows which factors most influenced "
        "the risk assessment for this specific applicant."
    )

    try:
        # use pre-built explainer - avoids utf-8 error
        shap_values = explainer.shap_values(input_data)

        # handle both old and new shap output formats
        if hasattr(shap_values, 'values'):
            sv = shap_values.values[0]
        else:
            sv = shap_values[0]

        importance_df = pd.DataFrame({
            "Feature": [feature_labels.get(f, f) for f in features],
            "SHAP Value": np.abs(sv),
            "Direction": [
                "Increases Risk" if v > 0 else "Reduces Risk"
                for v in sv
            ]
        }).sort_values("SHAP Value", ascending=True).tail(10)

        colors = [
            "#ff4444" if d == "Increases Risk" else "#44aa44"
            for d in importance_df["Direction"]
        ]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(
            importance_df["Feature"],
            importance_df["SHAP Value"],
            color=colors
        )
        ax.set_xlabel("Impact on Default Risk (|SHAP Value|)")
        ax.set_title("Key Factors Driving This Decision")

        legend_elements = [
            Patch(facecolor="#ff4444", label="Increases Risk"),
            Patch(facecolor="#44aa44", label="Reduces Risk")
        ]
        ax.legend(handles=legend_elements, loc="lower right")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Factor Breakdown")
        shap_df = pd.DataFrame({
            "Factor": [feature_labels.get(f, f) for f in features],
            "Impact on Risk": np.round(sv, 3),
            "Direction": [
                "🔴 Increases Risk" if x > 0
                else "🟢 Reduces Risk"
                for x in sv
            ]
        }).sort_values(
            "Impact on Risk", key=abs, ascending=False
        ).head(10)

        st.dataframe(shap_df, hide_index=True)

    except Exception as e:
        st.warning(f"Explanation could not be generated: {str(e)}")

else:
    st.info(
        "👈 Enter applicant details in the sidebar and "
        "click Assess Default Risk to get started!"
    )

st.divider()
st.markdown(
    "*Disclaimer: This dashboard is for educational purposes only. "
    "Built using the Home Credit Default Risk dataset from Kaggle. "
    "Not intended for actual credit decisioning.*"
)
