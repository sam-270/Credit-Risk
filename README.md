# 🏦 Credit Risk Assessment & Approval Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189fdd?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)

**An end-to-end supervised ML pipeline that automates credit card approval decisions with SHAP & LIME model interpretability.**

<br/><br/>

[![🚀 Launch Live Streamlit App](https://img.shields.io/badge/🚀_Launch_Live_Streamlit_App-10B981?style=for-the-badge)](https://sami-credit-risk.streamlit.app/)

</div>

---

## 📋 Overview

This project architects a complete machine learning pipeline to **predict credit card default risk** using the [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset (30,000 records, 24 features). It includes:

- 🧹 **Data Preprocessing** — Cleaning, encoding, and scaling with `sklearn` pipelines
- 🔧 **Feature Engineering** — 8 domain-specific derived features (utilization rate, payment trends, etc.)
- 🤖 **Multi-Model Training** — Logistic Regression, Random Forest, Gradient Boosting, and XGBoost
- 📊 **Evaluation** — 5-fold stratified CV, ROC curves, Precision-Recall curves, confusion matrices
- 🔍 **Explainability** — SHAP (TreeExplainer) and LIME for global & local interpretability
- 🌐 **Deployment** — Interactive Streamlit web application with real-time predictions

## 🏗️ Architecture

```
Project1-Credit-Risk/
├── run_pipeline.py              # One-command orchestrator
├── requirements.txt
├── src/
│   ├── data_preprocessing.py    # Download, clean, encode, scale
│   ├── feature_engineering.py   # Derived features, importance analysis, RFE
│   ├── model_training.py        # Multi-model CV & hyperparameter tuning
│   ├── model_evaluation.py      # Metrics, ROC, PR curves, comparison
│   └── explainability.py        # SHAP & LIME interpretability
├── app/
│   └── streamlit_app.py         # Interactive web dashboard
├── models/                      # Saved models & metadata
├── data/
│   ├── raw/                     # Original UCI dataset
│   └── processed/               # Cleaned & split CSVs
├── outputs/
│   ├── figures/                 # Evaluation & explainability plots
│   └── reports/                 # CSV reports
└── deployment/
    ├── Dockerfile
    └── deploy_ec2.sh            # AWS EC2 deployment script
```

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/sam-270/Credit-Risk-Assessment.git
cd Project1-Credit-Risk

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python run_pipeline.py
```

This automatically downloads the dataset, trains all models, evaluates them, and generates SHAP/LIME explanations.

### 3. Launch the Web App

```bash
streamlit run app/streamlit_app.py
```

### 4. Run Individual Steps

```bash
python run_pipeline.py --step preprocess
python run_pipeline.py --step train
python run_pipeline.py --step evaluate
python run_pipeline.py --step explain
```

## 📊 Results

| Model | Accuracy | F1 Score | AUC-ROC |
|-------|----------|----------|---------|
| Logistic Regression | 0.7163 | 0.4867 | 0.7218 |
| Random Forest | 0.7968 | 0.5101 | 0.7606 |
| **Gradient Boosting** | **0.8153** | **0.4655** | **0.7702** |
| XGBoost (Tuned) | 0.7672 | 0.4969 | 0.7366 |

> **Best model: Gradient Boosting** with AUC-ROC of **0.7702** on the held-out test set across 30,000 applicant records.

## 🔍 Explainability

The pipeline implements a **hybrid interpretability workflow** following industry best practices:

- **Global Interpretability**: SHAP summary plots reveal which features drive predictions across the entire portfolio
- **Local Interpretability**: SHAP waterfall plots explain *why* a specific applicant was approved or denied
- **LIME Explanations**: Provide simpler, linear explanations for non-technical stakeholders

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **ML Framework** | Scikit-learn, XGBoost |
| **Explainability** | SHAP, LIME |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Web App** | Streamlit |
| **Deployment** | Docker, AWS EC2 |

## 📝 Dataset

- **Name**: Default of Credit Card Clients
- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **Records**: 30,000
- **Features**: 24 (demographics, payment history, bill amounts)
- **Target**: Binary (default / no default)

## 👤 Author

**Mohammad Sami Kazi**
- GitHub: [@sam-270](https://github.com/sam-270)
- LinkedIn: [mohammad-sami-27s4n](https://linkedin.com/in/mohammad-sami-27s4n)

---

<div align="center">
⭐ Star this repo if you found it useful!
</div>
