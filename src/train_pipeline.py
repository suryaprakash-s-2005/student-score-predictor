import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging, ensure_dirs
from src.data_loader import load_data
from src.train import train_pipeline
from src.evaluate import evaluate_pipeline

logger = setup_logging("pipeline")


def run_full_pipeline():
    logger.info("=" * 60)
    logger.info("STUDENT EXAM SCORE PREDICTOR - FULL PIPELINE")
    logger.info("=" * 60)

    ensure_dirs()

    logger.info("\n[STEP 1/4] Loading dataset...")
    df = load_data()
    logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    logger.info("\n[STEP 2/4] Training models with hyperparameter tuning...")
    best_model, best_name, results = train_pipeline()

    logger.info("\n[STEP 3/4] Evaluating best model (enhanced metrics)...")
    metrics = evaluate_pipeline()

    logger.info("\n[STEP 4/4] Pipeline complete!")
    logger.info(f"Best model: {best_name}")
    logger.info(f"R² Score: {metrics['R²']:.4f}")
    logger.info(f"RMSE: {metrics['RMSE']:.4f}")
    logger.info(f"MAE: {metrics['MAE']:.4f}")
    logger.info("\nAll outputs saved to:")
    logger.info("  - models/score_model.pkl")
    logger.info("  - outputs/plots/")
    logger.info("  - outputs/reports/")
    logger.info("  - data/student_scores.csv")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_full_pipeline()
