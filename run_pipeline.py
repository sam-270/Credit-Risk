"""
run_pipeline.py — Credit Risk Assessment & Approval Pipeline
=============================================================
One-command orchestrator that runs preprocessing → feature analysis
→ training → evaluation → explainability, end to end.

Usage
-----
    python run_pipeline.py            # full pipeline
    python run_pipeline.py --step preprocess
    python run_pipeline.py --step train
    python run_pipeline.py --step evaluate
    python run_pipeline.py --step explain

Author: Mohammad Sami Kazi
"""

import argparse
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


def main(step: str = "all") -> None:
    t0 = time.time()

    # ------------------------------------------------------------------ #
    # 1. PREPROCESSING
    # ------------------------------------------------------------------ #
    if step in ("all", "preprocess"):
        logger.info("=" * 60)
        logger.info("  STEP 1 — Data Preprocessing")
        logger.info("=" * 60)
        from src.data_preprocessing import run_preprocessing_pipeline

        X_train, X_test, y_train, y_test, scaler = run_preprocessing_pipeline()
    else:
        import pandas as pd, os

        base = os.path.dirname(os.path.abspath(__file__))
        dp = os.path.join(base, "data", "processed")
        X_train = pd.read_csv(os.path.join(dp, "X_train.csv"))
        X_test = pd.read_csv(os.path.join(dp, "X_test.csv"))
        y_train = pd.read_csv(os.path.join(dp, "y_train.csv")).squeeze("columns")
        y_test = pd.read_csv(os.path.join(dp, "y_test.csv")).squeeze("columns")

    # ------------------------------------------------------------------ #
    # 2. FEATURE ANALYSIS
    # ------------------------------------------------------------------ #
    if step in ("all",):
        logger.info("\n" + "=" * 60)
        logger.info("  STEP 2 — Feature Importance Analysis")
        logger.info("=" * 60)
        from src.feature_engineering import analyze_feature_importance

        analyze_feature_importance(X_train, y_train)

    # ------------------------------------------------------------------ #
    # 3. MODEL TRAINING
    # ------------------------------------------------------------------ #
    if step in ("all", "train"):
        logger.info("\n" + "=" * 60)
        logger.info("  STEP 3 — Model Training & Hyperparameter Tuning")
        logger.info("=" * 60)
        from src.model_training import train_and_save_pipeline

        best_model, cv_results, best_params = train_and_save_pipeline(
            X_train, y_train
        )

    # ------------------------------------------------------------------ #
    # 4. EVALUATION
    # ------------------------------------------------------------------ #
    if step in ("all", "evaluate"):
        logger.info("\n" + "=" * 60)
        logger.info("  STEP 4 — Model Evaluation & Comparison")
        logger.info("=" * 60)
        from src.model_evaluation import compare_all_models

        models, comparison = compare_all_models(X_test, y_test)

    # ------------------------------------------------------------------ #
    # 5. EXPLAINABILITY
    # ------------------------------------------------------------------ #
    if step in ("all", "explain"):
        logger.info("\n" + "=" * 60)
        logger.info("  STEP 5 — SHAP & LIME Explainability")
        logger.info("=" * 60)
        from src.explainability import run_full_explainability

        run_full_explainability()

    elapsed = time.time() - t0
    logger.info("\n🎉 Pipeline finished in %.1f s", elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Credit Risk Assessment Pipeline"
    )
    parser.add_argument(
        "--step",
        choices=["all", "preprocess", "train", "evaluate", "explain"],
        default="all",
        help="Pipeline step to run (default: all)",
    )
    args = parser.parse_args()
    main(step=args.step)
