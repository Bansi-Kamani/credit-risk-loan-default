import gradio as gr
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# load model and explainer
components = joblib.load("credit_risk_model.joblib")
explainer = joblib.load("shap_explainer.joblib")

model = components["model"]
features = components["features"]
threshold = components["threshold"]
performance = components["performance"]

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

def predict(
    ext_source_2, ext_source_3, age, days_employed,
    amt_credit, amt_annuity, amt_goods_price,
    debt_ratio, active_loans, months_since_last_loan
):
    # convert to model format
    days_employed_model = -abs(days_employed * 365)
    days_birth_model = -abs(age * 365)
    recent_credit_model = -abs(months_since_last_loan * 30)

    # create input dataframe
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

    # predict
    proba = model.predict_proba(input_data)[0][1]
    prediction = "HIGH RISK 🔴" if proba >= threshold else "LOW RISK 🟢"

    # result text
    result = f"""
## Risk Assessment Result

**Default Probability:** {proba:.1%}
**Risk Decision:** {prediction}
**Decision Threshold:** {threshold:.0%}

**Model Performance:** AUC {performance['auc']:.4f} | Gini {performance['gini']:.4f} | KS {performance['ks']:.4f}
    """

    # shap chart
    shap_values = explainer.shap_values(input_data)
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

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#ff4444", label="Increases Risk"),
        Patch(facecolor="#44aa44", label="Reduces Risk")
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    plt.tight_layout()

    # factor breakdown table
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

    return result, fig, shap_df

# build gradio interface
with gr.Blocks(title="Credit Risk Dashboard") as demo:

    gr.Markdown("# 🏦 Credit Risk Scoring Dashboard")
    gr.Markdown("*Powered by XGBoost with SHAP Explainability*")
    gr.Markdown("*For educational purposes only — built on Home Credit Default Risk dataset (Kaggle)*")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Applicant Details")
            ext_source_2 = gr.Slider(0, 1, value=0.5, step=0.01,
                label="External Credit Score 2 (0=Poor, 1=Excellent)")
            ext_source_3 = gr.Slider(0, 1, value=0.5, step=0.01,
                label="External Credit Score 3 (0=Poor, 1=Excellent)")
            age = gr.Slider(20, 70, value=35, step=1,
                label="Applicant Age (years)")
            days_employed = gr.Slider(0, 55, value=3, step=1,
                label="Years with Current Employer")
            amt_credit = gr.Number(value=500000,
                label="Loan Amount Requested (₹)")
            amt_annuity = gr.Number(value=25000,
                label="Monthly Loan Repayment (₹)")
            amt_goods_price = gr.Number(value=450000,
                label="Value of Goods Being Purchased (₹)")
            debt_ratio = gr.Slider(0, 1, value=0.3, step=0.01,
                label="Current Debt as % of Total Credit")
            active_loans = gr.Slider(0, 20, value=2, step=1,
                label="Number of Active Loans at Other Banks")
            months_since_last_loan = gr.Slider(0, 120, value=6, step=1,
                label="Months Since Last Loan Application")

            btn = gr.Button("Assess Default Risk", variant="primary")

        with gr.Column():
            result_text = gr.Markdown()
            shap_plot = gr.Plot(label="SHAP Feature Importance")
            shap_table = gr.Dataframe(label="Factor Breakdown")

    btn.click(
        fn=predict,
        inputs=[
            ext_source_2, ext_source_3, age, days_employed,
            amt_credit, amt_annuity, amt_goods_price,
            debt_ratio, active_loans, months_since_last_loan
        ],
        outputs=[result_text, shap_plot, shap_table]
    )

demo.launch()
