"""
Model Evaluation Module — Credit Risk Assessment Pipeline
==========================================================
Generates classification reports, confusion matrices, ROC curves,
Precision-Recall curves, and a multi-model comparison table.

Author: Mohammad Sami Kazi
"""

import os
import logging

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
import joblib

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
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


# ---------------------------------------------------------------------------
# Classification Report
# ---------------------------------------------------------------------------
def generate_classification_report(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> tuple[dict, dict]:
    """Print and return a sklearn classification report + key metrics."""
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    report = classification_report(
        y_test, y_pred, target_names=["No Default", "Default"], output_dict=True
    )
    report_str = classification_report(
        y_test, y_pred, target_names=["No Default", "Default"]
    )

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob) if y_prob is not None else None,
    }

    logger.info("\n%s\n%s\n%s", "=" * 55, f"  Classification Report — {model_name}", "=" * 55)
    logger.info("\n%s", report_str)
    if metrics["roc_auc"] is not None:
        logger.info("AUC-ROC : %.4f", metrics["roc_auc"])

    return report, metrics


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
    output_dir: str | None = None,
) -> np.ndarray:
    """Plot and save a styled confusion-matrix heatmap."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"],
        annot_kws={"size": 16},
        linewidths=0.8,
        linecolor="white",
    )
    ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — {model_name}", fontsize=15, fontweight="bold"
    )
    plt.tight_layout()

    safe = model_name.lower().replace(" ", "_")
    path = os.path.join(output_dir, f"confusion_matrix_{safe}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", path)
    return cm


# ---------------------------------------------------------------------------
# ROC Curves
# ---------------------------------------------------------------------------
def plot_roc_curves(
    models_dict: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | None = None,
) -> None:
    """Plot ROC curves for every model on a single figure."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    colours = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
    fig, ax = plt.subplots(figsize=(10, 8))

    for idx, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc_val = auc(fpr, tpr)
            ax.plot(
                fpr,
                tpr,
                color=colours[idx % len(colours)],
                lw=2.5,
                label=f"{name}  (AUC = {roc_auc_val:.4f})",
            )

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.4, label="Random Baseline")
    ax.set(
        xlim=[0, 1],
        ylim=[0, 1.05],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
    )
    ax.xaxis.label.set(fontsize=13, fontweight="bold")
    ax.yaxis.label.set(fontsize=13, fontweight="bold")
    ax.set_title("ROC Curves — Model Comparison", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "roc_curves_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("ROC curves saved → %s", path)


# ---------------------------------------------------------------------------
# Precision-Recall Curves
# ---------------------------------------------------------------------------
def plot_precision_recall_curves(
    models_dict: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | None = None,
) -> None:
    """Plot PR curves for every model on a single figure."""
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    colours = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
    fig, ax = plt.subplots(figsize=(10, 8))

    for idx, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            prec, rec, _ = precision_recall_curve(y_test, y_prob)
            ap = average_precision_score(y_test, y_prob)
            ax.plot(
                rec,
                prec,
                color=colours[idx % len(colours)],
                lw=2.5,
                label=f"{name}  (AP = {ap:.4f})",
            )

    ax.set(xlabel="Recall", ylabel="Precision")
    ax.xaxis.label.set(fontsize=13, fontweight="bold")
    ax.yaxis.label.set(fontsize=13, fontweight="bold")
    ax.set_title(
        "Precision-Recall Curves — Model Comparison",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "precision_recall_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Precision-Recall curves saved → %s", path)


# ---------------------------------------------------------------------------
# Compare All Models
# ---------------------------------------------------------------------------
def compare_all_models(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Load every saved model, evaluate, and produce comparison artefacts."""
    if output_dir is None:
        output_dir = FIGURES_DIR

    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "Gradient Boosting": "gradient_boosting.pkl",
        "XGBoost": "xgboost.pkl",
    }

    models: dict = {}
    for name, fname in model_files.items():
        fpath = os.path.join(MODELS_DIR, fname)
        if os.path.exists(fpath):
            models[name] = joblib.load(fpath)

    if not models:
        logger.warning("No saved models found for comparison.")
        return {}, pd.DataFrame()

    all_metrics: dict = {}
    for name, model in models.items():
        _, metrics = generate_classification_report(model, X_test, y_test, name)
        all_metrics[name] = metrics
        plot_confusion_matrix(model, X_test, y_test, name, output_dir)

    plot_roc_curves(models, X_test, y_test, output_dir)
    plot_precision_recall_curves(models, X_test, y_test, output_dir)

    comparison = pd.DataFrame(all_metrics).T.sort_values("roc_auc", ascending=False)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    comparison.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"))

    logger.info("\n📊 Model Comparison:\n%s", comparison.to_string())
    return models, comparison


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_test = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(
        os.path.join(DATA_PROCESSED_DIR, "y_test.csv")
    ).squeeze("columns")

    models, comparison = compare_all_models(X_test, y_test)
