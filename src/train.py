import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.metrics import r2_score

from src.utils import (
    setup_logging,
    get_model_path,
    RANDOM_STATE,
    CV_FOLDS,
    RF_PARAM_GRID,
    TUNE_ITERATIONS,
    TUNE_CV,
)
from src.data_loader import load_data
from src.preprocess import preprocess_pipeline

logger = setup_logging("train")


def train_linear_model(X_train, y_train, X_test, y_test):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_score = r2_score(y_test, lr.predict(X_test))
    lr_cv = cross_val_score(lr, X_train, y_train, cv=CV_FOLDS, scoring="r2", n_jobs=-1)
    logger.info(f"Linear Regression - Test R²: {lr_score:.4f}, CV R²: {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")
    return lr, {"test_r2": lr_score, "cv_r2_mean": lr_cv.mean(), "cv_r2_std": lr_cv.std()}


def train_random_forest_tuned(X_train, y_train):
    logger.info("Tuning Random Forest with RandomizedSearchCV...")
    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    rf_cv = RandomizedSearchCV(
        rf, RF_PARAM_GRID, n_iter=TUNE_ITERATIONS,
        cv=TUNE_CV, scoring="r2", n_jobs=-1,
        random_state=RANDOM_STATE, verbose=1,
    )
    rf_cv.fit(X_train, y_train)
    logger.info(f"  Best RF params: {rf_cv.best_params_}")
    logger.info(f"  Best CV R²: {rf_cv.best_score_:.4f}")
    return rf_cv.best_estimator_, rf_cv.best_score_


def select_best_model(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_priority: float = 0.3,
) -> tuple:
    best_model = None
    best_name = ""
    best_score = -float("inf")
    results = {}

    for name, model_info in models.items():
        model = model_info["model"] if isinstance(model_info, dict) else model_info
        if model is None:
            continue

        y_pred = model.predict(X_test)
        test_r2 = r2_score(y_test, y_pred)

        cv_r2 = model_info.get("cv_r2_mean", 0) if isinstance(model_info, dict) else 0

        combined = (1 - cv_priority) * test_r2 + cv_priority * cv_r2

        results[name] = {
            "test_r2": test_r2,
            "cv_r2_mean": cv_r2,
            "combined_score": combined,
        }
        logger.info(f"{name:35s} Test R²: {test_r2:.4f}  CV R²: {cv_r2:.4f}  Combined: {combined:.4f}")

        if combined > best_score:
            best_score = combined
            best_model = model
            best_name = name

    logger.info(f"Best model: {best_name} with combined score = {best_score:.4f}")
    return best_model, best_name, results


def save_model(model, model_name: str, results: dict) -> str:
    artifacts = {
        "model": model,
        "model_name": model_name,
        "results": {k: v["test_r2"] for k, v in results.items()},
        "cv_results": {k: v["cv_r2_mean"] for k, v in results.items()},
        "feature_names": model.feature_names_in_.tolist()
            if hasattr(model, "feature_names_in_")
            else None,
    }
    path = get_model_path()
    joblib.dump(artifacts, path)
    logger.info(f"Model saved to {path}")
    return path


def train_pipeline():
    logger.info("=" * 60)
    logger.info("Starting Training Pipeline")
    logger.info("=" * 60)

    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_pipeline(df, fit=True)

    all_models = {}
    all_results = {}

    logger.info("\n--- Linear Regression ---")
    lr_model, lr_results = train_linear_model(X_train, y_train, X_test, y_test)
    all_models["Linear Regression"] = lr_model
    all_results["Linear Regression"] = lr_results

    logger.info("\n--- Random Forest (Tuned) ---")
    rf_model, rf_cv = train_random_forest_tuned(X_train, y_train)
    if rf_model is not None:
        rf_test = r2_score(y_test, rf_model.predict(X_test))
        logger.info(f"  Tuned RF Test R²: {rf_test:.4f}")
        all_models["Random Forest (Tuned)"] = rf_model
        all_results["Random Forest (Tuned)"] = {"test_r2": rf_test, "cv_r2_mean": rf_cv, "cv_r2_std": 0}

    combined_models = {}
    for name in all_models:
        combined_models[name] = {
            "model": all_models[name],
            **all_results[name],
        }

    best_model, best_name, results = select_best_model(combined_models, X_test, y_test)
    save_model(best_model, best_name, results)

    logger.info("\n" + "=" * 60)
    logger.info("Final Model Comparison (sorted by test R²):")
    logger.info("=" * 60)
    for name, info in sorted(
        results.items(), key=lambda x: x[1]["test_r2"], reverse=True
    ):
        logger.info(f"  {name:35s} Test R²: {info['test_r2']:.4f}  |  CV R²: {info['cv_r2_mean']:.4f}")

    logger.info(f"\n✓ Best model selected: {best_name}")
    return best_model, best_name, results


if __name__ == "__main__":
    train_pipeline()
