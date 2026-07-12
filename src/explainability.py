"""
Model Explainability Module — Credit Risk Assessment Pipeline
==============================================================
Implements SHAP (TreeExplainer) and LIME for both global and
local model interpretability.

Author: Mohammad Sami Kazi
"""

import os
import logging
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
import joblib

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")


# ---------------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------------
def compute_shap_values(model, X_train, X_test=None, model_type="tree"):
    """Compute SHAP values.

    Parameters
    ----------
    model_type : {'tree', 'kernel'}
        ``'tree'`` uses the fast ``TreeExplainer``; ``'kernel'`` falls back
        to the model-agnostic ``KernelExplainer``.
    """
    if X_test is None:
        X_test = X_train

    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
    else:
        bg = shap.sample(X_train, min(100, len(X_train)))
        explainer = shap.KernelExplainer(model.predict_proba, bg)

    shap_values = explainer.shap_values(X_test)
    return explainer, shap_values


def _positive_class_sv(shap_values):
    """Return SHAP values for the positive (default) class."""
    if isinstance(shap_values, list):
        return shap_values[1]
    return shap_values


# ---------------------------------------------------------------------------
# SHAP plots
# ---------------------------------------------------------------------------
def plot_shap_summary(shap_values, X_test, output_dir=None):
    """Global SHAP summary (beeswarm + bar chart)."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    sv = _positive_class_sv(shap_values)

    # Beeswarm
    plt.figure(figsize=(12, 10))
    shap.summary_plot(sv, X_test, show=False, max_display=20)
    plt.title(
        "SHAP Feature Importance — Global View",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "shap_summary_beeswarm.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # Bar
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv, X_test, plot_type="bar", show=False, max_display=20)
    plt.title(
        "SHAP Feature Importance — Bar Chart",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "shap_importance_bar.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    logger.info("SHAP summary plots saved → %s", output_dir)


def plot_shap_waterfall(
    explainer, shap_values, X_test, sample_idx=0, output_dir=None
):
    """Waterfall explanation for a single applicant."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    sv = _positive_class_sv(shap_values)

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = np.asarray(ev).ravel()
        base = ev[1] if len(ev) > 1 else ev[0]
    else:
        base = float(ev)
    data = (
        X_test.iloc[sample_idx].values
        if hasattr(X_test, "iloc")
        else X_test[sample_idx]
    )
    feat_names = (
        X_test.columns.tolist() if hasattr(X_test, "columns") else None
    )

    explanation = shap.Explanation(
        values=sv[sample_idx],
        base_values=base,
        data=data,
        feature_names=feat_names,
    )

    plt.figure(figsize=(12, 8))
    shap.waterfall_plot(explanation, show=False, max_display=15)
    plt.title(
        f"SHAP Waterfall — Applicant #{sample_idx}",
        fontsize=13,
        fontweight="bold",
        pad=20,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"shap_waterfall_sample_{sample_idx}.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    logger.info("SHAP waterfall saved for sample %d", sample_idx)


def plot_shap_dependence(shap_values, X_test, feature_name, output_dir=None):
    """Dependence plot for a single feature."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    sv = _positive_class_sv(shap_values)

    plt.figure(figsize=(10, 7))
    shap.dependence_plot(feature_name, sv, X_test, show=False)
    plt.title(
        f"SHAP Dependence — {feature_name}",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    safe = feature_name.lower().replace(" ", "_")
    plt.savefig(
        os.path.join(output_dir, f"shap_dependence_{safe}.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


# ---------------------------------------------------------------------------
# LIME
# ---------------------------------------------------------------------------
def lime_explanation(model, X_train, X_test, sample_idx=0, output_dir=None):
    """Generate a LIME explanation for one applicant."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    feature_names = (
        X_train.columns.tolist() if hasattr(X_train, "columns") else None
    )
    explainer = LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=["No Default", "Default"],
        mode="classification",
        random_state=42,
    )

    instance = (
        X_test.iloc[sample_idx].values
        if hasattr(X_test, "iloc")
        else X_test[sample_idx]
    )
    exp = explainer.explain_instance(
        instance, model.predict_proba, num_features=15, top_labels=2
    )

    # Use positive class label if available, else the first available
    available = exp.available_labels()
    label_to_use = 1 if 1 in available else available[0]
    fig = exp.as_pyplot_figure(label=label_to_use)
    fig.set_size_inches(12, 8)
    plt.title(
        f"LIME Explanation — Applicant #{sample_idx}",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"lime_explanation_sample_{sample_idx}.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    logger.info("LIME explanation saved for sample %d", sample_idx)
    return exp


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------
def run_full_explainability(model=None, X_train=None, X_test=None):
    """Run the complete SHAP + LIME explainability pipeline."""
    os.makedirs(FIGURES_DIR, exist_ok=True)

    if model is None:
        model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    if X_train is None:
        X_train = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_train.csv"))
    if X_test is None:
        X_test = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_test.csv"))

    # SHAP ---
    logger.info("Computing SHAP values …")
    explainer, shap_values = compute_shap_values(
        model, X_train, X_test, model_type="tree"
    )

    logger.info("Generating SHAP summary plots …")
    plot_shap_summary(shap_values, X_test)

    logger.info("Generating SHAP waterfall plots …")
    for idx in range(min(3, len(X_test))):
        plot_shap_waterfall(explainer, shap_values, X_test, sample_idx=idx)

    logger.info("Generating SHAP dependence plots …")
    for feat in ("PAY_1", "LIMIT_BAL", "PAY_2", "AGE"):
        if feat in X_test.columns:
            plot_shap_dependence(shap_values, X_test, feat)

    # LIME ---
    logger.info("Generating LIME explanations …")
    for idx in range(min(3, len(X_test))):
        lime_explanation(model, X_train, X_test, sample_idx=idx)

    logger.info("✅ Explainability pipeline complete!")
    return explainer, shap_values


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_full_explainability()
