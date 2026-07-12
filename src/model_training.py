"""
Model Training Module — Credit Risk Assessment Pipeline
========================================================
Trains Logistic Regression, Random Forest, Gradient Boosting,
and XGBoost classifiers with stratified cross-validation and
RandomizedSearchCV hyperparameter tuning.

Author: Mohammad Sami Kazi
"""

import os
import json
import time
import logging

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV,
)
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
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
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")


# ---------------------------------------------------------------------------
# Model Definitions
# ---------------------------------------------------------------------------
def get_models() -> dict:
    """Return a dictionary of baseline classifiers."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss",
            scale_pos_weight=3.5,
        ),
    }


# ---------------------------------------------------------------------------
# Cross-Validation
# ---------------------------------------------------------------------------
def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models: dict | None = None,
    cv_folds: int = 5,
) -> dict:
    """Run stratified *k*-fold CV for every model and return metrics."""
    if models is None:
        models = get_models()

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

    results: dict = {}
    for name, model in models.items():
        logger.info("Cross-validating  %s …", name)
        t0 = time.time()

        cv_out = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

        elapsed = time.time() - t0
        results[name] = {
            "accuracy": float(cv_out["test_accuracy"].mean()),
            "accuracy_std": float(cv_out["test_accuracy"].std()),
            "precision": float(cv_out["test_precision"].mean()),
            "precision_std": float(cv_out["test_precision"].std()),
            "recall": float(cv_out["test_recall"].mean()),
            "recall_std": float(cv_out["test_recall"].std()),
            "f1": float(cv_out["test_f1"].mean()),
            "f1_std": float(cv_out["test_f1"].std()),
            "roc_auc": float(cv_out["test_roc_auc"].mean()),
            "roc_auc_std": float(cv_out["test_roc_auc"].std()),
            "train_time_s": round(elapsed, 2),
        }

        logger.info(
            "  → AUC-ROC = %.4f ± %.4f   (%.1f s)",
            results[name]["roc_auc"],
            results[name]["roc_auc_std"],
            elapsed,
        )

    return results


# ---------------------------------------------------------------------------
# Hyperparameter Tuning
# ---------------------------------------------------------------------------
_PARAM_GRIDS: dict = {
    "XGBoost": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "gamma": [0, 0.1, 0.2, 0.3],
        "reg_alpha": [0, 0.01, 0.1, 1],
        "reg_lambda": [0.5, 1, 1.5, 2],
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
}

_BASE_MODELS: dict = {
    "XGBoost": lambda: XGBClassifier(
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss",
        scale_pos_weight=3.5,
    ),
    "Random Forest": lambda: RandomForestClassifier(
        random_state=42, n_jobs=-1, class_weight="balanced"
    ),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
}


def tune_best_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str = "XGBoost",
    n_iter: int = 50,
) -> tuple:
    """Tune hyperparameters with RandomizedSearchCV.

    Returns
    -------
    (best_estimator, best_params, best_auc_score)
    """
    if model_name not in _PARAM_GRIDS:
        raise ValueError(
            f"No tuning grid defined for '{model_name}'. "
            f"Available: {list(_PARAM_GRIDS)}"
        )

    logger.info("Tuning hyperparameters for %s …", model_name)
    base = _BASE_MODELS[model_name]()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        base,
        _PARAM_GRIDS[model_name],
        n_iter=n_iter,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)

    logger.info("Best AUC-ROC : %.4f", search.best_score_)
    logger.info("Best params  : %s", search.best_params_)

    return search.best_estimator_, search.best_params_, search.best_score_


# ---------------------------------------------------------------------------
# Full Training Pipeline
# ---------------------------------------------------------------------------
def train_and_save_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple:
    """Cross-validate → identify best model → tune → save.

    Returns
    -------
    (best_model, cv_results_dict, best_params)
    """
    for d in (MODELS_DIR, REPORTS_DIR):
        os.makedirs(d, exist_ok=True)

    # 1. Cross-validate all baselines
    cv_results = cross_validate_models(X_train, y_train)
    cv_df = pd.DataFrame(cv_results).T
    cv_df.to_csv(os.path.join(REPORTS_DIR, "cv_results.csv"))
    logger.info(
        "\nCross-Validation Summary:\n%s",
        cv_df[["accuracy", "f1", "roc_auc"]].to_string(),
    )

    # 2. Pick best by AUC-ROC
    best_name = max(cv_results, key=lambda k: cv_results[k]["roc_auc"])
    logger.info("🏆 Best baseline model: %s", best_name)

    # 3. Tune
    best_model, best_params, best_score = tune_best_model(
        X_train, y_train, model_name=best_name
    )

    # 4. Refit on full training set
    best_model.fit(X_train, y_train)

    # 5. Save best model
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))

    metadata = {
        "model_name": best_name,
        "best_params": {k: str(v) for k, v in best_params.items()},
        "cv_auc_roc": float(best_score),
        "training_samples": int(X_train.shape[0]),
        "n_features": int(X_train.shape[1]),
        "feature_names": X_train.columns.tolist(),
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Best model saved → %s", MODELS_DIR)

    # 6. Save all baseline models (for comparative evaluation)
    all_models = get_models()
    for name, model in all_models.items():
        model.fit(X_train, y_train)
        safe = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODELS_DIR, f"{safe}.pkl"))

    return best_model, cv_results, best_params


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_train = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_train.csv"))
    y_train = pd.read_csv(
        os.path.join(DATA_PROCESSED_DIR, "y_train.csv")
    ).squeeze("columns")

    best_model, cv_results, best_params = train_and_save_pipeline(
        X_train, y_train
    )
