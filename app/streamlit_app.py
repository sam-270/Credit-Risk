"""
Streamlit Web Application — Credit Risk Assessment Engine
=========================================================
Executive dark-navy credit risk dashboard featuring quick preset applicant
profiles, live Gradient Boosting probability scoring, interactive Plotly
SHAP risk-driver attributions, portfolio EDA, and model benchmarks.

Launch:
    streamlit run app/streamlit_app.py

Author: Mohammad Sami Kazi
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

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
    page_title="Credit Risk Engine | Mohammad Sami Kazi",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Midnight Navy Executive Theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at top right, #132238 0%, #0B1320 48%, #070D17 100%);
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1726 0%, #09101C 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(26, 54, 93, 0.45));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 20px;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #F8FAFC 0%, #38BDF8 55%, #10B981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.95rem;
        margin: 0;
    }
    .kpi-card {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #38BDF8;
        border-radius: 14px;
        padding: 18px 16px;
        text-align: left;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.5);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .kpi-value {
        font-size: 1.82rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 4px 0 2px 0;
    }
    .kpi-delta {
        font-size: 0.78rem;
        font-weight: 500;
    }
    .decision-box {
        border-radius: 14px;
        padding: 22px 24px;
        text-align: center;
        margin-bottom: 12px;
    }
    .section-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #F1F5F9;
        margin: 10px 0 6px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


def style_plotly(fig, height: int = 410, show_legend: bool = True):
    """Apply consistent midnight-navy styling to all Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.25)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        title_font=dict(size=15, color="#F8FAFC", family="Inter, sans-serif"),
        height=height,
        margin=dict(t=46, b=36, l=46, r=24),
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.75)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            font=dict(size=11, color="#E2E8F0"),
        ),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#38BDF8", font=dict(color="#F8FAFC", size=12)),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    return fig


def kpi_html(label: str, value: str, subtitle: str = "", accent: str = "#38BDF8") -> str:
    return (
        f'<div class="kpi-card" style="border-top-color:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta" style="color:{accent};">{subtitle}</div>'
        f"</div>"
    )


def hero_header(title: str, subtitle: str):
    st.markdown(
        f'<div class="hero-banner"><div class="hero-title">{title}</div>'
        f'<p class="hero-sub">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Loaders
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
# Schema & Scoring Helpers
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

EDUCATION_MAP = {"Graduate School": 1, "University": 2, "High School": 3, "Other": 4}
MARRIAGE_MAP = {"Married": 1, "Single": 2, "Other": 3}
SEX_MAP = {"Male": 1, "Female": 2}

PRESETS = {
    "Prime Low-Risk": {
        "limit": 320_000, "age": 36, "sex": "Female", "edu": "Graduate School", "mar": "Married",
        "pays": ["Pay duly"] * 6,
        "bills": [18_000, 15_000, 16_000, 14_000, 12_000, 10_000],
        "pamts": [18_000, 15_000, 16_000, 14_000, 12_000, 10_000],
    },
    "Borderline Review": {
        "limit": 120_000, "age": 29, "sex": "Male", "edu": "University", "mar": "Single",
        "pays": ["1 month delay", "Pay duly", "1 month delay", "Pay duly", "Pay duly", "Pay duly"],
        "bills": [82_000, 79_000, 76_000, 71_000, 68_000, 64_000],
        "pamts": [3_500, 4_000, 3_000, 5_000, 4_000, 4_500],
    },
    "High-Risk Delinquent": {
        "limit": 50_000, "age": 24, "sex": "Male", "edu": "High School", "mar": "Single",
        "pays": ["3 months delay", "2 months delay", "2 months delay", "2 months delay", "1 month delay", "Pay duly"],
        "bills": [49_500, 48_200, 47_000, 46_500, 44_000, 41_000],
        "pamts": [0, 1_000, 0, 1_200, 1_500, 1_800],
    },
}


def encode_rows(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Transform raw applicant rows into the exact 26-column scaled schema."""
    scaler = load_scaler()
    feature_names = load_feature_names()
    raw = df_raw.copy()
    raw = pd.get_dummies(raw, columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True, dtype=int)
    for col in feature_names:
        if col not in raw.columns:
            raw[col] = 0
    raw = raw[feature_names]

    num_cols = ["LIMIT_BAL", "AGE"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
    present_num = [c for c in num_cols if c in raw.columns]
    if present_num:
        raw[present_num] = scaler.transform(raw[present_num])
    return raw


def _extract_shap_matrix(explainer, X_scaled: pd.DataFrame) -> np.ndarray:
    sv = explainer.shap_values(X_scaled)
    if isinstance(sv, list):
        return np.asarray(sv[1])
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


@st.cache_data
def compute_portfolio_shap_sample(n_rows: int = 250):
    """Compute live SHAP matrix (or model importance fallback) on a stratified sample."""
    df = load_raw_data()
    model = load_model()
    feature_names = load_feature_names()
    if df.empty:
        return None, None, None

    sample = df.sample(min(n_rows, len(df)), random_state=42).reset_index(drop=True)
    X_raw = sample.drop(columns=["DEFAULT"], errors="ignore")
    X_sc = encode_rows(X_raw)
    probs = model.predict_proba(X_sc)[:, 1]

    shap_vals = None
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = _extract_shap_matrix(explainer, X_sc)
        except Exception:
            shap_vals = None
    return sample, X_sc, (probs, shap_vals, feature_names)


def make_gauge(prob: float) -> go.Figure:
    colour = "#10B981" if prob < 0.30 else "#F59E0B" if prob < 0.50 else "#EF4444"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#F8FAFC"}},
            title={"text": "Predicted Default Probability", "font": {"size": 14, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8"}},
                "bar": {"color": colour, "thickness": 0.72},
                "bgcolor": "rgba(30, 41, 59, 0.55)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [30, 50], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [50, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {"line": {"color": "#F8FAFC", "width": 2.5}, "thickness": 0.85, "value": prob * 100},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        height=265,
        margin=dict(t=55, b=16, l=36, r=36),
    )
    return fig


def plot_local_drivers(shap_row: np.ndarray, feat_names: list, raw_row: dict, title: str):
    df_drv = pd.DataFrame({"Feature": feat_names, "Contribution": shap_row})
    df_drv["Abs"] = df_drv["Contribution"].abs()
    top12 = df_drv.sort_values("Abs", ascending=True).tail(12).copy()
    top12["Direction"] = np.where(top12["Contribution"] >= 0, "Increases Risk", "Reduces Risk")
    top12["Label"] = top12["Feature"].apply(
        lambda f: f"{f} ({raw_row[f]:,.0f})" if f in raw_row and isinstance(raw_row[f], (int, float, np.number)) else f
    )

    fig = px.bar(
        top12,
        x="Contribution",
        y="Label",
        orientation="h",
        color="Direction",
        color_discrete_map={"Increases Risk": "#EF4444", "Reduces Risk": "#10B981"},
        text="Contribution",
        title=title,
        labels={"Contribution": "SHAP Log-Odds Impact", "Label": ""},
    )
    fig.update_traces(texttemplate="%{text:+.3f}", textposition="outside")
    return style_plotly(fig, height=430)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏦 Credit Risk Engine")
    st.caption("UCI Credit Card Dataset (30k Accounts) • Gradient Boosting + XAI")
    st.divider()
    page = st.radio(
        "Navigation",
        ["🔮 Predict Risk", "📈 Portfolio EDA", "📊 Model Benchmarks", "🔍 Explainability (XAI)"],
        label_visibility="collapsed",
    )
    st.divider()
    meta = load_metadata()
    if meta:
        st.markdown("**Production Model**")
        st.caption(f"Algorithm: **{meta.get('model_name', 'N/A')}**")
        st.caption(f"CV AUC-ROC: **{meta.get('cv_auc_roc', 0):.4f}**")
        st.caption(f"Schema: **{meta.get('n_features', 'N/A')} features**")
        st.caption(f"Train Rows: **{meta.get('training_samples', 0):,}**")
    st.divider()
    st.caption("Built by **Mohammad Sami Kazi**")


# =========================================================================
# PAGE 1 — Predict Risk
# =========================================================================
if page == "🔮 Predict Risk":
    hero_header(
        "Applicant Credit Risk Assessment",
        "Score applicant default risk in real time using Gradient Boosting + interactive SHAP driver attribution.",
    )

    # Preset Profile Selector (1-click instant demo!)
    st.markdown("**Quick-Load Sample Applicant Profile:**")
    p_cols = st.columns(3)
    for col_btn, p_name in zip(p_cols, PRESETS.keys()):
        if col_btn.button(f"Load: {p_name}", use_container_width=True):
            p = PRESETS[p_name]
            st.session_state["limit_bal"] = p["limit"]
            st.session_state["age"] = p["age"]
            st.session_state["sex"] = p["sex"]
            st.session_state["education"] = p["edu"]
            st.session_state["marriage"] = p["mar"]
            for i in range(6):
                st.session_state[f"pay_{i+1}"] = p["pays"][i]
                st.session_state[f"bill_{i+1}"] = p["bills"][i]
                st.session_state[f"pamt_{i+1}"] = p["pamts"][i]

    default_p = PRESETS["Borderline Review"]
    with st.form("prediction_form"):
        st.markdown("#### 👤 Demographics & Credit Limit")
        c1, c2, c3, c4, c5 = st.columns(5)
        limit_bal = c1.number_input("Credit Limit (NT$)", 10_000, 1_000_000, st.session_state.get("limit_bal", default_p["limit"]), step=10_000)
        age = c2.number_input("Age", 18, 80, st.session_state.get("age", default_p["age"]))
        sex = c3.selectbox("Sex", list(SEX_MAP.keys()), index=list(SEX_MAP.keys()).index(st.session_state.get("sex", default_p["sex"])))
        education = c4.selectbox("Education", list(EDUCATION_MAP.keys()), index=list(EDUCATION_MAP.keys()).index(st.session_state.get("education", default_p["edu"])))
        marriage = c5.selectbox("Marriage", list(MARRIAGE_MAP.keys()), index=list(MARRIAGE_MAP.keys()).index(st.session_state.get("marriage", default_p["mar"])))

        st.markdown("#### 📅 Repayment Status (Past 6 Months: M1 = Most Recent)")
        pay_cols_ui = st.columns(6)
        pay_values = []
        pay_keys = list(PAY_STATUS_MAP.keys())
        for i, col_ui in enumerate(pay_cols_ui, start=1):
            cur_pay = st.session_state.get(f"pay_{i}", default_p["pays"][i - 1])
            val = col_ui.selectbox(f"Month {i}", pay_keys, index=pay_keys.index(cur_pay), key=f"f_pay_{i}")
            pay_values.append(PAY_STATUS_MAP[val])

        st.markdown("#### 💳 Statement Bills & Payments (NT$)")
        bill_cols_ui = st.columns(6)
        bill_values = [
            col_ui.number_input(f"Bill M{i}", 0, 1_000_000, st.session_state.get(f"bill_{i}", default_p["bills"][i - 1]), step=5_000, key=f"f_bill_{i}")
            for i, col_ui in enumerate(bill_cols_ui, start=1)
        ]
        pamt_cols_ui = st.columns(6)
        pamt_values = [
            col_ui.number_input(f"Paid M{i}", 0, 1_000_000, st.session_state.get(f"pamt_{i}", default_p["pamts"][i - 1]), step=1_000, key=f"f_pamt_{i}")
            for i, col_ui in enumerate(pamt_cols_ui, start=1)
        ]

        submitted = st.form_submit_button("⚡ Assess Credit Risk", use_container_width=True, type="primary")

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

        model = load_model()
        X_input = encode_rows(pd.DataFrame([form_data]))
        prob = float(model.predict_proba(X_input)[0][1])

        util_pct = (bill_values[0] / max(limit_bal, 1)) * 100
        pay_ratio = (sum(pamt_values) / max(sum(bill_values), 1)) * 100
        late_cnt = sum(1 for p in pay_values if p > 0)

        st.markdown("---")
        r1, r2 = st.columns([1.0, 1.15])
        with r1:
            if prob < 0.30:
                st.markdown(
                    '<div class="decision-box" style="background:rgba(16,185,129,0.14); border:1px solid #10B981;">'
                    '<div style="font-size:2rem;">✅</div>'
                    '<div style="font-size:1.4rem; font-weight:800; color:#10B981;">LOW RISK — AUTO-APPROVE</div>'
                    '<div style="color:#94A3B8; font-size:0.88rem; margin-top:4px;">Strong repayment profile below 30% risk cutoff.</div></div>',
                    unsafe_allow_html=True,
                )
            elif prob < 0.50:
                st.markdown(
                    '<div class="decision-box" style="background:rgba(245,158,11,0.14); border:1px solid #F59E0B;">'
                    '<div style="font-size:2rem;">⚠️</div>'
                    '<div style="font-size:1.4rem; font-weight:800; color:#F59E0B;">MODERATE RISK — MANUAL REVIEW</div>'
                    '<div style="color:#94A3B8; font-size:0.88rem; margin-top:4px;">Borderline signals; verify income & credit utilization.</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="decision-box" style="background:rgba(239,68,68,0.14); border:1px solid #EF4444;">'
                    '<div style="font-size:2rem;">⛔</div>'
                    '<div style="font-size:1.4rem; font-weight:800; color:#EF4444;">HIGH RISK — DECLINE / FLAG</div>'
                    '<div style="color:#94A3B8; font-size:0.88rem; margin-top:4px;">Elevated default probability (>= 50% threshold).</div></div>',
                    unsafe_allow_html=True,
                )

            b1, b2, b3 = st.columns(3)
            b1.markdown(kpi_html("Utilization", f"{util_pct:.0f}%", "Latest Bill / Limit", "#38BDF8"), unsafe_allow_html=True)
            b2.markdown(kpi_html("Pay / Bill", f"{pay_ratio:.0f}%", "6-Month Repayment", "#10B981"), unsafe_allow_html=True)
            b3.markdown(kpi_html("Late Months", f"{late_cnt} / 6", "Delay > 0 Months", "#F59E0B" if late_cnt > 0 else "#10B981"), unsafe_allow_html=True)

        with r2:
            st.plotly_chart(make_gauge(prob), use_container_width=True)

        # Interactive Plotly SHAP Driver Chart
        if HAS_SHAP:
            explainer = shap.TreeExplainer(model)
            sv = _extract_shap_matrix(explainer, X_input)[0]
            st.plotly_chart(
                plot_local_drivers(sv, X_input.columns.tolist(), form_data, "🔍 Top 12 Individual Risk Drivers (SHAP Attribution)"),
                use_container_width=True,
            )
        else:
            imp_df = pd.DataFrame({"Feature": X_input.columns.tolist(), "Importance": model.feature_importances_})
            top12 = imp_df.sort_values("Importance", ascending=True).tail(12)
            fig_fb = px.bar(top12, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#38BDF8"], title="Top Global Model Drivers")
            st.plotly_chart(style_plotly(fig_fb, height=380, show_legend=False), use_container_width=True)


# =========================================================================
# PAGE 2 — Portfolio EDA
# =========================================================================
elif page == "📈 Portfolio EDA":
    hero_header(
        "Portfolio Risk Explorer (30,000 Accounts)",
        "Interactive credit portfolio slicing across repayment behavior, credit limits, and demographics.",
    )

    df = load_raw_data()
    if df.empty:
        st.warning("Cleaned dataset not found.")
        st.stop()

    edu_labels = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}
    df_vis = df.copy()
    df_vis["Education_Label"] = df_vis["EDUCATION"].map(edu_labels).fillna("Other")
    df_vis["Default_Label"] = np.where(df_vis["DEFAULT"] == 1, "Default", "No Default")

    f1, f2 = st.columns(2)
    edu_pick = f1.multiselect("Filter Education Tier", list(edu_labels.values()), default=list(edu_labels.values()))
    lim_range = f2.slider("Credit Limit Range (NT$)", int(df_vis["LIMIT_BAL"].min()), int(df_vis["LIMIT_BAL"].max()), (10_000, 600_000), step=10_000)

    sub = df_vis[
        (df_vis["Education_Label"].isin(edu_pick))
        & (df_vis["LIMIT_BAL"] >= lim_range[0])
        & (df_vis["LIMIT_BAL"] <= lim_range[1])
    ]

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_html("Filtered Accounts", f"{len(sub):,}", f"Out of {len(df):,} Total", "#38BDF8"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Portfolio Default Rate", f"{sub['DEFAULT'].mean()*100:.1f}%", "Class Imbalance Target", "#EF4444"), unsafe_allow_html=True)
    k3.markdown(kpi_html("Median Credit Limit", f"NT${sub['LIMIT_BAL'].median():,.0f}", f"Avg Age: {sub['AGE'].mean():.1f} yrs", "#10B981"), unsafe_allow_html=True)
    late_def = sub[sub["PAY_1"] >= 2]["DEFAULT"].mean() * 100 if (sub["PAY_1"] >= 2).any() else 0
    k4.markdown(kpi_html("2+ Mo Late Default Rate", f"{late_def:.1f}%", "vs. On-Time Borrowers", "#F59E0B"), unsafe_allow_html=True)

    st.markdown("")
    r1_l, r1_r = st.columns(2)

    with r1_l:
        pay_grp = sub.groupby("PAY_1").agg(Default_Rate=("DEFAULT", "mean"), Count=("DEFAULT", "count")).reset_index()
        pay_grp["Default_Pct"] = (pay_grp["Default_Rate"] * 100).round(1)
        fig_pay = px.bar(
            pay_grp, x="PAY_1", y="Default_Pct", color="Default_Pct",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"], text="Default_Pct",
            title="Default Rate (%) by Most Recent Payment Status (PAY_1)",
            labels={"PAY_1": "Repayment Status (-2/-1=Duly, 0=Revolving, 1+=Months Late)", "Default_Pct": "Default Rate (%)"},
        )
        fig_pay.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_pay.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_pay, height=400, show_legend=False), use_container_width=True)

    with r1_r:
        edu_grp = sub.groupby("Education_Label")["DEFAULT"].mean().mul(100).reset_index().sort_values("DEFAULT", ascending=False)
        fig_edu = px.bar(
            edu_grp, x="Education_Label", y="DEFAULT", color="DEFAULT",
            color_continuous_scale=["#38BDF8", "#F59E0B", "#EF4444"], text="DEFAULT",
            title="Default Rate (%) by Education Tier",
            labels={"Education_Label": "", "DEFAULT": "Default Rate (%)"},
        )
        fig_edu.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_edu.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_edu, height=400, show_legend=False), use_container_width=True)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        fig_box = px.box(
            sub.sample(min(5000, len(sub)), random_state=42),
            x="Default_Label", y="LIMIT_BAL", color="Default_Label",
            color_discrete_map={"No Default": "#10B981", "Default": "#EF4444"},
            title="Credit Limit Distribution by Default Outcome",
            labels={"Default_Label": "", "LIMIT_BAL": "Credit Limit (NT$)"},
        )
        st.plotly_chart(style_plotly(fig_box, height=400, show_legend=False), use_container_width=True)

    with r2_r:
        fin_cols = ["LIMIT_BAL", "AGE", "PAY_1", "BILL_AMT1", "PAY_AMT1", "DEFAULT"]
        corr = sub[fin_cols].corr()
        fig_corr = px.imshow(
            corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Key Feature Correlation Matrix",
        )
        st.plotly_chart(style_plotly(fig_corr, height=400, show_legend=False), use_container_width=True)


# =========================================================================
# PAGE 3 — Model Benchmarks
# =========================================================================
elif page == "📊 Model Benchmarks":
    hero_header(
        "Model Performance & Cross-Validation Benchmarks",
        "Holdout test metrics and 5-fold stratified CV comparison across 4 classification architectures.",
    )

    comparison = load_comparison()
    cv = load_cv_results()

    if not comparison.empty:
        best_name = comparison.index[0]
        best = comparison.iloc[0]
        cv_auc = cv.loc[best_name, "roc_auc"] if (not cv.empty and best_name in cv.index) else 0
        cv_std = cv.loc[best_name, "roc_auc_std"] if (not cv.empty and best_name in cv.index) else 0

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi_html("Winning Model", str(best_name), "Selected on Test AUC-ROC", "#10B981"), unsafe_allow_html=True)
        k2.markdown(kpi_html("Test ROC-AUC", f"{best.get('roc_auc', 0):.4f}", f"vs 0.7218 LogReg Baseline", "#38BDF8"), unsafe_allow_html=True)
        k3.markdown(kpi_html("Test Accuracy", f"{best.get('accuracy', 0)*100:.2f}%", f"F1 Score: {best.get('f1_score', 0):.4f}", "#818CF8"), unsafe_allow_html=True)
        k4.markdown(kpi_html("5-Fold CV AUC", f"{cv_auc:.4f}", f"± {cv_std:.4f} Fold Variance", "#F59E0B"), unsafe_allow_html=True)

        st.markdown("")
        c1, c2 = st.columns(2)
        with c1:
            comp_m = comparison.reset_index().rename(columns={"index": "Model", "accuracy": "Accuracy", "roc_auc": "ROC-AUC", "f1_score": "F1 Score"})
            comp_long = comp_m.melt(id_vars="Model", value_vars=["ROC-AUC", "Accuracy", "F1 Score"], var_name="Metric", value_name="Score")
            fig_cmp = px.bar(
                comp_long, x="Model", y="Score", color="Metric", barmode="group",
                color_discrete_map={"ROC-AUC": "#38BDF8", "Accuracy": "#10B981", "F1 Score": "#818CF8"},
                text="Score", title="Holdout Test Comparison Across 4 Models",
            )
            fig_cmp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_cmp.update_yaxes(range=[0, 1.0])
            st.plotly_chart(style_plotly(fig_cmp, height=430), use_container_width=True)

        with c2:
            if not cv.empty:
                cv_df = cv.reset_index().rename(columns={"index": "Model"}).sort_values("roc_auc", ascending=True)
                fig_cv = go.Figure()
                fig_cv.add_trace(
                    go.Bar(
                        y=cv_df["Model"], x=cv_df["roc_auc"], orientation="h",
                        error_x=dict(type="data", array=cv_df["roc_auc_std"], color="#F8FAFC"),
                        marker_color=["#64748B", "#818CF8", "#38BDF8", "#10B981"],
                        text=[f"{v:.4f} (±{s:.4f}) · {t:.1f}s" for v, s, t in zip(cv_df["roc_auc"], cv_df["roc_auc_std"], cv_df["train_time_s"])],
                        textposition="inside",
                    )
                )
                fig_cv.update_layout(title="5-Fold Stratified CV ROC-AUC (± Std Dev & Fit Time)")
                fig_cv.update_xaxes(range=[0.65, 0.85], title="Mean CV ROC-AUC")
                st.plotly_chart(style_plotly(fig_cv, height=430, show_legend=False), use_container_width=True)

        st.markdown('<div class="section-title">📋 Detailed Benchmark Table</div>', unsafe_allow_html=True)
        st.dataframe(comparison.style.format("{:.4f}"), use_container_width=True)

        roc_p = os.path.join(FIGURES_DIR, "roc_curves_comparison.png")
        pr_p = os.path.join(FIGURES_DIR, "precision_recall_curves.png")
        if os.path.exists(roc_p) or os.path.exists(pr_p):
            with st.expander("View Saved Evaluation Curve Images"):
                e1, e2 = st.columns(2)
                if os.path.exists(roc_p):
                    e1.image(roc_p, use_container_width=True, caption="ROC Curves")
                if os.path.exists(pr_p):
                    e2.image(pr_p, use_container_width=True, caption="Precision-Recall Curves")


# =========================================================================
# PAGE 4 — Explainability (XAI)
# =========================================================================
elif page == "🔍 Explainability (XAI)":
    hero_header(
        "Model Explainability & Audit Explorer (SHAP)",
        "Inspect global feature drivers and audit individual applicant risk explanations interactively.",
    )

    sample, X_sc, pack = compute_portfolio_shap_sample(250)
    if sample is None:
        st.warning("Dataset or model artifacts missing.")
        st.stop()

    probs, shap_vals, feature_names = pack
    model = load_model()

    col_l, col_r = st.columns([1.0, 1.05])
    with col_l:
        if shap_vals is not None:
            mean_abs = np.abs(shap_vals).mean(axis=0)
            imp_df = pd.DataFrame({"Feature": feature_names, "Mean |SHAP|": mean_abs}).sort_values("Mean |SHAP|", ascending=True).tail(12)
            fig_glob = px.bar(
                imp_df, x="Mean |SHAP|", y="Feature", orientation="h",
                color="Mean |SHAP|", color_continuous_scale=["#1E293B", "#38BDF8", "#10B981"],
                text="Mean |SHAP|", title="Global SHAP Importance (Top 12 Features)",
            )
            fig_glob.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_glob.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_plotly(fig_glob, height=440, show_legend=False), use_container_width=True)
        else:
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_}).sort_values("Importance", ascending=True).tail(12)
            fig_glob = px.bar(imp_df, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#38BDF8"], title="Global Tree Importance (Top 12)")
            st.plotly_chart(style_plotly(fig_glob, height=440, show_legend=False), use_container_width=True)

    with col_r:
        dep_feat = st.selectbox("Inspect Dependence Plot for Feature", ["PAY_1", "LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"])
        if shap_vals is not None and dep_feat in feature_names:
            f_idx = feature_names.index(dep_feat)
            dep_df = pd.DataFrame({
                dep_feat: sample[dep_feat].values,
                "SHAP Impact": shap_vals[:, f_idx],
                "Risk Prob %": (probs * 100).round(1),
            })
            fig_dep = px.scatter(
                dep_df, x=dep_feat, y="SHAP Impact", color="Risk Prob %",
                color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
                title=f"SHAP Dependence: {dep_feat} vs. Default Risk Impact",
            )
            fig_dep.add_hline(y=0, line_dash="dash", line_color="#64748B")
            st.plotly_chart(style_plotly(fig_dep, height=390, show_legend=False), use_container_width=True)

    # Individual Sample Applicant Auditor
    st.markdown('<div class="section-title">🔎 Audit Individual Portfolio Sample</div>', unsafe_allow_html=True)
    idx_pick = st.slider("Select Portfolio Sample Index", 0, len(sample) - 1, 0)
    raw_row = sample.iloc[idx_pick].to_dict()
    prob_i = float(probs[idx_pick])
    actual_i = int(raw_row.get("DEFAULT", 0))

    a1, a2, a3, a4 = st.columns(4)
    a1.markdown(kpi_html("Predicted Risk", f"{prob_i*100:.1f}%", "Gradient Boosting Score", "#EF4444" if prob_i >= 0.5 else "#10B981"), unsafe_allow_html=True)
    a2.markdown(kpi_html("Actual Outcome", "DEFAULT" if actual_i == 1 else "PAID DULY", f"Sample Row #{idx_pick}", "#EF4444" if actual_i == 1 else "#10B981"), unsafe_allow_html=True)
    a3.markdown(kpi_html("Credit Limit", f"NT${raw_row.get('LIMIT_BAL', 0):,.0f}", f"Recent Delay (PAY_1): {raw_row.get('PAY_1', 0)}", "#38BDF8"), unsafe_allow_html=True)
    a4.markdown(kpi_html("Latest Bill", f"NT${raw_row.get('BILL_AMT1', 0):,.0f}", f"Latest Payment: NT${raw_row.get('PAY_AMT1', 0):,.0f}", "#818CF8"), unsafe_allow_html=True)

    if shap_vals is not None:
        st.plotly_chart(
            plot_local_drivers(shap_vals[idx_pick], feature_names, raw_row, f"Applicant #{idx_pick} Risk Breakdown"),
            use_container_width=True,
        )
