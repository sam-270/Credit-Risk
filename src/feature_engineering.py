"""
Feature Engineering Module — Credit Risk Assessment Pipeline
=============================================================
Creates meaningful derived features from raw credit-card data,
analyses feature importance via multiple methods, and performs
Recursive Feature Elimination (RFE) for selection.

Author: Mohammad Sami Kazi
"""

import os
import logging

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")


# ---------------------------------------------------------------------------
# Derived Features
# ---------------------------------------------------------------------------
def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer domain-specific features from raw credit-card columns.

    New features created
    --------------------
    * ``AVG_BILL_AMT``          – mean bill amount over 6 months
    * ``AVG_PAY_AMT``           – mean payment amount over 6 months
    * ``PAY_TO_BILL_RATIO``     – total payments / total bills  (clipped 0–10)
    * ``CREDIT_UTILIZATION``    – latest bill / credit limit     (clipped 0–5)
    * ``PAY_DELAY_TREND``       – recent delays minus older delays
    * ``MAX_PAY_DELAY``         – worst repayment status in 6 months
    * ``NUM_LATE_PAYMENTS``     – count of months with delay > 0
    * ``BALANCE_GROWTH``        – bill growth ratio latest vs oldest
    """
    df = df.copy()

    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    pay_status_cols = [f"PAY_{i}" for i in range(1, 7)]

    avail_bill = [c for c in bill_cols if c in df.columns]
    avail_pay = [c for c in pay_amt_cols if c in df.columns]
    avail_status = [c for c in pay_status_cols if c in df.columns]

    # Average bill & payment amounts
    if avail_bill:
        df["AVG_BILL_AMT"] = df[avail_bill].mean(axis=1)
    if avail_pay:
        df["AVG_PAY_AMT"] = df[avail_pay].mean(axis=1)

    # Payment-to-bill ratio
    if avail_bill and avail_pay:
        total_bill = df[avail_bill].sum(axis=1)
        total_pay = df[avail_pay].sum(axis=1)
        df["PAY_TO_BILL_RATIO"] = np.where(
            total_bill > 0, total_pay / total_bill, 0
        ).clip(0, 10)

    # Credit utilization
    if "LIMIT_BAL" in df.columns and avail_bill:
        df["CREDIT_UTILIZATION"] = np.where(
            df["LIMIT_BAL"] > 0,
            df[avail_bill[0]] / df["LIMIT_BAL"],
            0,
        ).clip(0, 5)

    # Payment delay trend (positive = worsening)
    if len(avail_status) >= 3:
        recent = df[avail_status[:3]].mean(axis=1)
        older = df[avail_status[-3:]].mean(axis=1)
        df["PAY_DELAY_TREND"] = recent - older

    # Maximum & count of late payments
    if avail_status:
        df["MAX_PAY_DELAY"] = df[avail_status].max(axis=1)
        df["NUM_LATE_PAYMENTS"] = (df[avail_status] > 0).sum(axis=1)

    # Balance growth rate
    if len(avail_bill) >= 2:
        denom = df[avail_bill[-1]].abs().replace(0, np.nan)
        df["BALANCE_GROWTH"] = (
            (df[avail_bill[0]] - df[avail_bill[-1]]) / denom
        ).clip(-10, 10).fillna(0)

    logger.info(
        "Feature engineering complete — %d total columns (incl. derived)",
        len(df.columns),
    )
    return df


# ---------------------------------------------------------------------------
# Feature Importance Analysis
# ---------------------------------------------------------------------------
def analyze_feature_importance(
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: str | None = None,
) -> dict[str, pd.Series]:
    """Rank features using mutual information, correlation, and Random Forest.

    Returns
    -------
    dict[str, pd.Series]
        Keys: ``'mutual_information'``, ``'correlation'``, ``'random_forest'``
    """
    if output_dir is None:
        output_dir = FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    # 1. Mutual Information
    mi = pd.Series(
        mutual_info_classif(X, y, random_state=42), index=X.columns
    ).sort_values(ascending=False)

    # 2. Correlation with target
    corr = X.corrwith(y).abs().sort_values(ascending=False)

    # 3. Random Forest importance
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    rf.fit(X, y)
    rf_imp = pd.Series(
        rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    results = {
        "mutual_information": mi,
        "correlation": corr,
        "random_forest": rf_imp,
    }

    # ---- Plot comparison ----
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    palette = ["#2196F3", "#4CAF50", "#FF9800"]
    titles = ["Mutual Information", "Abs. Correlation", "Random Forest"]

    for ax, (key, colour, title) in zip(
        axes, zip(results.keys(), palette, titles)
    ):
        results[key].head(15).plot(
            kind="barh", ax=ax, color=colour, edgecolor="white", linewidth=0.5
        )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.invert_yaxis()
        ax.tick_params(labelsize=10)

    fig.suptitle(
        "Feature Importance — Triple-Method Comparison",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "feature_importance_comparison.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    logger.info("Feature-importance comparison plot saved → %s", output_dir)
    return results


# ---------------------------------------------------------------------------
# Recursive Feature Elimination
# ---------------------------------------------------------------------------
def select_features_rfe(
    X: pd.DataFrame,
    y: pd.Series,
    n_features: int = 20,
) -> tuple[list[str], pd.Series]:
    """Select the top-*n* features using RFE with Random Forest.

    Returns
    -------
    (selected_features, feature_ranking)
    """
    estimator = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    rfe = RFE(estimator, n_features_to_select=n_features, step=1)
    rfe.fit(X, y)

    selected = X.columns[rfe.support_].tolist()
    ranking = pd.Series(rfe.ranking_, index=X.columns).sort_values()

    logger.info("RFE selected %d features: %s", len(selected), selected)
    return selected, ranking


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_train = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_train.csv"))
    y_train = pd.read_csv(
        os.path.join(DATA_PROCESSED_DIR, "y_train.csv")
    ).squeeze("columns")

    importance = analyze_feature_importance(X_train, y_train)
    selected, rankings = select_features_rfe(X_train, y_train)

    print("\n🏆 Top 10 Features by Mutual Information:")
    print(importance["mutual_information"].head(10).to_string())
