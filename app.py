
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# page config
st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="🏦",
    layout="wide"
)

# load model
@st.cache_resource
def load_model():
    with open("credit_risk_model.pkl", "rb") as f:
        return pickle.load(f)

components = load_model()
model = components["model"]
features = components["features"]
threshold = components["threshold"]
performance = components["performance"]

# title
st.title("🏦 Credit Risk Scoring Dashboard")
st.markdown("*Powered by XGBoost with SHAP Explainability*")

# performance metrics at top
st.subheader("Model Performance")
col1, col2, col3 = st.columns(3)
col1.metric("AUC", f"{performance['auc']:.4f}")
col2.metric("Gini", f"{performance['gini']:.4f}")
col3.metric("KS Statistic", f"{performance['ks']:.4f}")

st.divider()

# sidebar inputs
st.sidebar.header("Applicant Details")

ext_source_2 = st.sidebar.slider(
    "External Credit Score 2",
    0.0, 1.0, 0.5, 0.01
)
ext_source_3 = st.sidebar.slider(
    "External Credit Score 3",
    0.0, 1.0, 0.5, 0.01
)
days_employed = st.sidebar.number_input(
    "Days Employed (negative)",
    -20000, 0, -1000
)
days_birth = st.sidebar.number_input(
    "Days Birth (negative)",
    -25000, -6000, -12000
)
amt_credit = st.sidebar.number_input(
    "Credit Amount",
    45000, 4050000, 500000
)
amt_annuity = st.sidebar.number_input(
    "Annuity Amount",
    1615, 258025, 25000
)
amt_goods_price = st.sidebar.number_input(
    "Goods Price",
    40500, 4050000, 450000
)
debt_to_credit_ratio = st.sidebar.slider(
    "Debt to Credit Ratio",
    0.0, 1.0, 0.3, 0.01
)
active_loans = st.sidebar.number_input(
    "Active Loans",
    0, 20, 2
)
recent_credit = st.sidebar.number_input(
    "Recent Credit (days)",
    -5000, 0, -100
)

# predict button
if st.sidebar.button("🔍 Predict Default Risk"):

    # create input dataframe
    input_data = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    # fill known inputs
    input_map = {
        'EXT_SOURCE_2': ext_source_2,
        'EXT_SOURCE_3': ext_source_3,
        'DAYS_EMPLOYED': days_employed,
        'DAYS_BIRTH': days_birth,
        'AMT_CREDIT': amt_credit,
        'AMT_ANNUITY': amt_annuity,
        'AMT_GOODS_PRICE': amt_goods_price,
        'debt_to_credit_ratio': debt_to_credit_ratio,
        'active_loans': active_loans,
        'recent_credit': recent_credit
    }

    for col, val in input_map.items():
        if col in input_data.columns:
            input_data[col] = val

    # predict
    proba = model.predict_proba(input_data)[0][1]
    prediction = "HIGH RISK 🔴" if proba >= threshold else "LOW RISK 🟢"

    # results
    st.subheader("Prediction Result")
    col1, col2 = st.columns(2)

    col1.metric(
        "Default Probability",
        f"{proba:.1%}",
        delta=f"Threshold: {threshold:.0%}"
    )
    col2.metric("Risk Assessment", prediction)

    # probability gauge
    st.progress(float(proba))

    # shap explanation
    st.subheader("Why This Decision?")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        input_data,
        plot_type="bar",
        show=False
    )
    st.pyplot(fig)

    # risk factors
    st.subheader("Key Risk Factors")
    shap_df = pd.DataFrame({
        'Feature': features,
        'SHAP Value': shap_values[0],
        'Impact': ['Increases Risk' if x > 0
                  else 'Reduces Risk' for x in shap_values[0]]
    }).sort_values('SHAP Value', key=abs, ascending=False).head(10)

    st.dataframe(shap_df)

else:
    st.info("👈 Enter applicant details in the sidebar and click Predict!")
