"""
Streamlit Web Application — Credit Risk Assessment & Approval Pipeline
=======================================================================
Interactive dashboard for real-time credit risk prediction with SHAP
waterfall explanations and model performance analytics.

Launch:
    streamlit run app/streamlit_app.py

Author: Mohammad Sami Kazi
"""

import os
import sys
import json

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Assessment Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Premium Dark-Themed UI
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* --- Global --- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* --- Sidebar --- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    /* --- KPI Cards --- */
    .kpi-card {
        background: linear-gradient(135deg, rgba(30,41,59,0.85), rgba(15,23,42,0.95));
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        backdrop-filter: blur(12px);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(99,102,241,0.18);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 6px;
    }

    /* --- Result Cards --- */
    .result-approved {
        background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(6,78,59,0.25));
        border: 1px solid rgba(16,185,129,0.4);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    .result-denied {
        background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(127,29,29,0.25));
        border: 1px solid rgba(239,68,68,0.4);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }

    /* --- Headers --- */
    .gradient-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    .sub-header {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 32px;
    }

    /* --- Tabs --- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 20px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model / Data Loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))


@st.cache_resource
def load_scaler():
    return joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))


@st.cache_data
def load_metadata():
    path = os.path.join(MODELS_DIR, "model_metadata.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_feature_names():
    path = os.path.join(MODELS_DIR, "feature_names.csv")
    if os.path.exists(path):
        return pd.read_csv(path, header=None).squeeze("columns").tolist()
    return []


@st.cache_data
def load_cv_results():
    path = os.path.join(REPORTS_DIR, "cv_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_comparison():
    path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_raw_data():
    path = os.path.join(DATA_DIR, "cleaned_data.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------
PAY_STATUS_MAP = {
    "Pay duly": -1,
    "1 month delay": 1,
    "2 months delay": 2,
    "3 months delay": 3,
    "4 months delay": 4,
    "5 months delay": 5,
    "6 months delay": 6,
    "7 months delay": 7,
    "8 months delay": 8,
    "9+ months delay": 9,
}

EDUCATION_MAP = {
    "Graduate School": 1,
    "University": 2,
    "High School": 3,
    "Other": 4,
}

MARRIAGE_MAP = {"Married": 1, "Single": 2, "Other": 3}
SEX_MAP = {"Male": 1, "Female": 2}


def build_input_df(form_data: dict) -> pd.DataFrame:
    """Convert form inputs to a feature DataFrame matching training schema."""
    scaler = load_scaler()
    feature_names = load_feature_names()

    # Build a raw single-row dataframe
    raw = pd.DataFrame([form_data])

    # One-hot encode (same as preprocessing)
    cat_cols = ["SEX", "EDUCATION", "MARRIAGE"]
    raw = pd.get_dummies(raw, columns=cat_cols, drop_first=True, dtype=int)

    # Ensure all expected columns exist
    for col in feature_names:
        if col not in raw.columns:
            raw[col] = 0
    raw = raw[feature_names]

    # Scale numerical columns
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    num_cols = ["LIMIT_BAL", "AGE"] + bill_cols + pay_amt_cols
    present_num = [c for c in num_cols if c in raw.columns]
    if present_num:
        raw[present_num] = scaler.transform(raw[present_num])

    return raw


def make_gauge(prob: float, label: str) -> go.Figure:
    """Create a Plotly gauge for risk probability."""
    colour = (
        "#10b981" if prob < 0.3 else "#f59e0b" if prob < 0.6 else "#ef4444"
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 42, "color": "white"}},
            title={"text": label, "font": {"size": 16, "color": "#94a3b8"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#475569",
                    "tickfont": {"color": "#94a3b8"},
                },
                "bar": {"color": colour, "thickness": 0.7},
                "bgcolor": "rgba(30,41,59,0.6)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(16,185,129,0.12)"},
                    {"range": [30, 60], "color": "rgba(245,158,11,0.12)"},
                    {"range": [60, 100], "color": "rgba(239,68,68,0.12)"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 2},
                    "thickness": 0.8,
                    "value": prob * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(t=60, b=20, l=40, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏦 Navigation")
    page = st.radio(
        "Go to",
        ["🔮 Predict Risk", "📈 Data Explorer (EDA)", "📊 Model Performance", "🔍 Explainability"],
        label_visibility="collapsed",
    )
    st.divider()
    meta = load_metadata()
    if meta:
        st.markdown("### Model Info")
        st.markdown(f"**Algorithm:** {meta.get('model_name', 'N/A')}")
        st.markdown(f"**CV AUC-ROC:** {meta.get('cv_auc_roc', 0):.4f}")
        st.markdown(f"**Features:** {meta.get('n_features', 'N/A')}")
        st.markdown(f"**Train Samples:** {meta.get('training_samples', 'N/A'):,}")
    st.divider()
    st.caption("Built by Mohammad Sami Kazi")


# =========================================================================
# PAGE 1 — Predict Risk
# =========================================================================
if page == "🔮 Predict Risk":
    st.markdown('<div class="gradient-header">Credit Risk Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Enter applicant details to get an instant credit-risk assessment with AI-powered explanations.</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.markdown("#### 👤 Demographics")
        c1, c2, c3, c4, c5 = st.columns(5)
        limit_bal = c1.number_input("Credit Limit (NT$)", 10_000, 1_000_000, 200_000, step=10_000)
        age = c2.number_input("Age", 18, 80, 30)
        sex = c3.selectbox("Sex", list(SEX_MAP.keys()))
        education = c4.selectbox("Education", list(EDUCATION_MAP.keys()))
        marriage = c5.selectbox("Marriage", list(MARRIAGE_MAP.keys()))

        st.markdown("#### 📅 Repayment Status (past 6 months)")
        pay_cols_ui = st.columns(6)
        pay_values = []
        for i, col_ui in enumerate(pay_cols_ui, start=1):
            val = col_ui.selectbox(f"Month {i}", list(PAY_STATUS_MAP.keys()), key=f"pay_{i}")
            pay_values.append(PAY_STATUS_MAP[val])

        st.markdown("#### 💳 Bill Amounts (NT$)")
        bill_cols_ui = st.columns(6)
        bill_values = []
        for i, col_ui in enumerate(bill_cols_ui, start=1):
            val = col_ui.number_input(f"Bill Mth {i}", 0, 1_000_000, 50_000, step=5_000, key=f"bill_{i}")
            bill_values.append(val)

        st.markdown("#### 💰 Payment Amounts (NT$)")
        pamt_cols_ui = st.columns(6)
        pamt_values = []
        for i, col_ui in enumerate(pamt_cols_ui, start=1):
            val = col_ui.number_input(f"Paid Mth {i}", 0, 1_000_000, 5_000, step=1_000, key=f"pamt_{i}")
            pamt_values.append(val)

        submitted = st.form_submit_button("⚡ Assess Risk", use_container_width=True, type="primary")

    if submitted:
        form_data = {
            "LIMIT_BAL": limit_bal,
            "SEX": SEX_MAP[sex],
            "EDUCATION": EDUCATION_MAP[education],
            "MARRIAGE": MARRIAGE_MAP[marriage],
            "AGE": age,
        }
        for i in range(6):
            form_data[f"PAY_{i + 1}"] = pay_values[i]
            form_data[f"BILL_AMT{i + 1}"] = bill_values[i]
            form_data[f"PAY_AMT{i + 1}"] = pamt_values[i]

        try:
            model = load_model()
            X_input = build_input_df(form_data)
            prob = model.predict_proba(X_input)[0][1]
            pred = int(prob >= 0.5)

            st.markdown("---")
            r1, r2 = st.columns([1, 1])

            with r1:
                if pred == 0:
                    st.markdown(
                        '<div class="result-approved">'
                        '<span style="font-size:3rem">✅</span><br>'
                        '<span style="font-size:1.5rem; font-weight:700; color:#10b981">APPROVED — Low Risk</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="result-denied">'
                        '<span style="font-size:3rem">⛔</span><br>'
                        '<span style="font-size:1.5rem; font-weight:700; color:#ef4444">DENIED — High Risk</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )

            with r2:
                st.plotly_chart(make_gauge(prob, "Default Probability"), use_container_width=True)

            # SHAP waterfall for this prediction
            st.markdown("#### 🔍 Why this decision? (SHAP Explanation)")
            with st.spinner("Computing explanation …"):
                explainer = shap.TreeExplainer(model)
                sv = explainer.shap_values(X_input)
                sv_pos = sv[1] if isinstance(sv, list) else sv
                base_val = (
                    explainer.expected_value[1]
                    if isinstance(explainer.expected_value, (list, np.ndarray))
                    else explainer.expected_value
                )
                explanation = shap.Explanation(
                    values=sv_pos[0],
                    base_values=base_val,
                    data=X_input.iloc[0].values,
                    feature_names=X_input.columns.tolist(),
                )
                fig_shap, ax_shap = plt.subplots(figsize=(12, 6))
                shap.waterfall_plot(explanation, show=False, max_display=12)
                st.pyplot(fig_shap, use_container_width=True)
                plt.close(fig_shap)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# =========================================================================
# PAGE 2 — Data Explorer (EDA)
# =========================================================================
elif page == "📈 Data Explorer (EDA)":
    st.markdown('<div class="gradient-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Interactive data profiling and distribution analysis.</div>', unsafe_allow_html=True)
    
    df = load_raw_data()
    if df.empty:
        st.warning("Data not found. Please run the pipeline first to generate cleaned_data.csv.")
    else:
        st.markdown("### 🗃️ Dataset Snapshot")
        st.dataframe(df.head(10), use_container_width=True)
        
        c1, c2 = st.columns(2)
        
        with c1:
            st.markdown("### 📉 Default Rate by Education")
            edu_def = df.groupby('EDUCATION')['DEFAULT'].mean().reset_index()
            edu_map = {1: "Graduate", 2: "University", 3: "High School", 4: "Others"}
            edu_def['EDUCATION'] = edu_def['EDUCATION'].map(edu_map)
            fig_edu = px.bar(edu_def, x='EDUCATION', y='DEFAULT', color='DEFAULT', 
                             color_continuous_scale="reds",
                             labels={"DEFAULT": "Default Rate"})
            fig_edu.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_edu, use_container_width=True)
            
        with c2:
            st.markdown("### 📊 Credit Limit Distribution")
            fig_limit = px.box(df, x='DEFAULT', y='LIMIT_BAL', color='DEFAULT',
                               labels={"DEFAULT": "Default Status", "LIMIT_BAL": "Credit Limit (NT$)"})
            fig_limit.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_limit, use_container_width=True)
            
        st.markdown("### 🌡️ Financial Feature Correlation")
        fin_cols = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1', 'DEFAULT']
        corr = df[fin_cols].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r")
        fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_corr, use_container_width=True)

# =========================================================================
# PAGE 3 — Model Performance
# =========================================================================
elif page == "📊 Model Performance":
    st.markdown('<div class="gradient-header">Model Performance Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Cross-validation results, ROC curves, and multi-model comparison.</div>', unsafe_allow_html=True)

    # KPI row
    comparison = load_comparison()
    if not comparison.empty:
        best = comparison.iloc[0]
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        for col_ui, label, value, fmt in [
            (kpi1, "Best Model", comparison.index[0], "s"),
            (kpi2, "AUC-ROC", best.get("roc_auc", 0), ".4f"),
            (kpi3, "Accuracy", best.get("accuracy", 0), ".4f"),
            (kpi4, "F1 Score", best.get("f1_score", 0), ".4f"),
        ]:
            with col_ui:
                display = value if fmt == "s" else f"{value:{fmt}}"
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-value">{display}</div>'
                    f'<div class="kpi-label">{label}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("### 📋 Model Comparison Table")
        st.dataframe(comparison.style.format("{:.4f}"), use_container_width=True)

    # Saved plots
    st.markdown("### 📈 ROC Curves")
    roc_path = os.path.join(FIGURES_DIR, "roc_curves_comparison.png")
    if os.path.exists(roc_path):
        st.image(roc_path, use_container_width=True)
    else:
        st.info("Run the pipeline to generate ROC curves.")

    pr_path = os.path.join(FIGURES_DIR, "precision_recall_curves.png")
    if os.path.exists(pr_path):
        st.markdown("### 📉 Precision-Recall Curves")
        st.image(pr_path, use_container_width=True)

    # Cross-validation
    cv = load_cv_results()
    if not cv.empty:
        st.markdown("### 🔄 Cross-Validation Results (5-Fold)")
        st.dataframe(cv.style.format("{:.4f}"), use_container_width=True)


# =========================================================================
# PAGE 3 — Explainability
# =========================================================================
elif page == "🔍 Explainability":
    st.markdown('<div class="gradient-header">Model Explainability</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">SHAP & LIME interpretability — understand what drives the model\'s decisions.</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["🐝 SHAP Global", "💧 SHAP Waterfall", "🍋 LIME"])

    with tab1:
        st.markdown("### Global Feature Importance (SHAP)")
        for name in ("shap_summary_beeswarm.png", "shap_importance_bar.png"):
            p = os.path.join(FIGURES_DIR, name)
            if os.path.exists(p):
                st.image(p, use_container_width=True)

    with tab2:
        st.markdown("### Individual Prediction Explanations")
        for idx in range(3):
            p = os.path.join(FIGURES_DIR, f"shap_waterfall_sample_{idx}.png")
            if os.path.exists(p):
                st.image(p, use_container_width=True, caption=f"Applicant #{idx}")

    with tab3:
        st.markdown("### LIME — Local Explanations")
        for idx in range(3):
            p = os.path.join(FIGURES_DIR, f"lime_explanation_sample_{idx}.png")
            if os.path.exists(p):
                st.image(p, use_container_width=True, caption=f"Applicant #{idx}")

    # Dependence plots
    st.markdown("### SHAP Dependence Plots")
    dep_cols = st.columns(2)
    for i, feat in enumerate(("pay_1", "limit_bal", "pay_2", "age")):
        p = os.path.join(FIGURES_DIR, f"shap_dependence_{feat}.png")
        if os.path.exists(p):
            dep_cols[i % 2].image(p, use_container_width=True)
