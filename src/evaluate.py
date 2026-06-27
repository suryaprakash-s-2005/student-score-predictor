import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    explained_variance_score,
    max_error,
)

from src.utils import (
    setup_logging,
    get_model_path,
    get_plots_dir,
    get_reports_dir,
    TARGET,
)
from src.data_loader import load_data
from src.preprocess import preprocess_pipeline

logger = setup_logging("evaluate")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)
    max_err = max_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-10))) * 100
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R²": r2,
        "Explained Variance": evs,
        "Max Error": max_err,
        "MAPE (%)": mape,
    }


def save_report(metrics: dict, model_name: str, additional_info: str = "") -> str:
    report_dir = get_reports_dir()
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, "evaluation_report.txt")

    lines = [
        "=" * 50,
        "Model Evaluation Report",
        "=" * 50,
        f"Model: {model_name}",
        f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "-" * 50,
        "Performance Metrics:",
        f"  MAE  (Mean Absolute Error)      : {metrics['MAE']:.4f}",
        f"  MSE  (Mean Squared Error)       : {metrics['MSE']:.4f}",
        f"  RMSE (Root MSE)                 : {metrics['RMSE']:.4f}",
        f"  R²   (R-squared)                : {metrics['R²']:.4f}",
        f"  Explained Variance              : {metrics['Explained Variance']:.4f}",
        f"  Max Error                       : {metrics['Max Error']:.4f}",
        f"  MAPE (Mean Abs % Error)         : {metrics['MAPE (%)']:.2f}%",
        "-" * 50,
    ]

    if additional_info:
        lines.append(additional_info)
        lines.append("-" * 50)

    lines.append("Interpretation:")
    lines.append(f"  - MAE: On average, predictions are off by ±{metrics['MAE']:.2f} score points")
    lines.append(f"  - RMSE: Larger errors are penalized — RMSE = {metrics['RMSE']:.2f}")
    lines.append(f"  - R²: The model explains {metrics['R²']*100:.1f}% of variance in Exam Scores")
    lines.append(f"  - MAPE: Average percentage error is {metrics['MAPE (%)']:.2f}%")
    lines.append(f"  - EVS: Explained variance score = {metrics['Explained Variance']:.4f}")
    lines.append("=" * 50)

    with open(path, "w") as f:
        f.write("\n".join(lines))

    logger.info(f"Report saved to {path}")
    return path


def plot_actual_vs_predicted(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    save: bool = True,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidth=0.5)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect Prediction",
    )

    r2 = r2_score(y_test, y_pred)
    ax.text(
        0.05, 0.95, f"R² = {r2:.4f}",
        transform=ax.transAxes, fontsize=14,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Actual Exam Score", fontweight="bold")
    ax.set_ylabel("Predicted Exam Score", fontweight="bold")
    ax.set_title("Actual vs Predicted Exam Scores", fontweight="bold", fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save:
        plots_dir = get_plots_dir()
        os.makedirs(plots_dir, exist_ok=True)
        path = os.path.join(plots_dir, "actual_vs_predicted.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {path}")

    return fig


def plot_residuals(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    save: bool = True,
) -> plt.Figure:
    residuals = y_test - y_pred
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].scatter(y_pred, residuals, alpha=0.5, edgecolors="k", linewidth=0.5)
    axes[0, 0].axhline(y=0, color="r", linestyle="--", linewidth=2)
    axes[0, 0].set_xlabel("Predicted Exam Score", fontweight="bold")
    axes[0, 0].set_ylabel("Residuals", fontweight="bold")
    axes[0, 0].set_title("Residuals vs Predicted", fontweight="bold")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].hist(residuals, bins=30, edgecolor="black", alpha=0.7)
    axes[0, 1].axvline(x=0, color="r", linestyle="--", linewidth=2)
    axes[0, 1].set_xlabel("Residual Value", fontweight="bold")
    axes[0, 1].set_ylabel("Frequency", fontweight="bold")
    axes[0, 1].set_title("Residual Distribution", fontweight="bold")
    axes[0, 1].grid(True, alpha=0.3)

    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot (Normality Check)", fontweight="bold")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(np.arange(len(residuals)), residuals, "o-", alpha=0.5, markersize=3)
    axes[1, 1].axhline(y=0, color="r", linestyle="--", linewidth=2)
    axes[1, 1].set_xlabel("Sample Index", fontweight="bold")
    axes[1, 1].set_ylabel("Residuals", fontweight="bold")
    axes[1, 1].set_title("Residuals Order Plot", fontweight="bold")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        plots_dir = get_plots_dir()
        os.makedirs(plots_dir, exist_ok=True)
        path = os.path.join(plots_dir, "residuals.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {path}")

    return fig


def plot_feature_importance(
    model,
    feature_names: list[str],
    save: bool = True,
) -> plt.Figure:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "Feature Importance (Tree-based)"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        title = "Feature Importance (Linear |coef|)"
    else:
        logger.warning("Model does not expose feature importances or coefficients")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "Feature importance not available for this model",
                ha="center", va="center", fontsize=14)
        return fig

    if feature_names is None or len(feature_names) != len(importances):
        feature_names = [f"Feature_{i}" for i in range(len(importances))]

    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    importance_df = importance_df.sort_values("Importance", ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(importance_df)))
    ax.barh(importance_df["Feature"], importance_df["Importance"], color=colors)
    ax.set_xlabel("Importance", fontweight="bold")
    ax.set_ylabel("Feature", fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=14)
    ax.grid(True, alpha=0.3, axis="x")

    for i, v in enumerate(importance_df["Importance"]):
        ax.text(v + max(importances) * 0.01, i, f"{v:.3f}",
                va="center", fontsize=9)

    plt.tight_layout()
    if save:
        plots_dir = get_plots_dir()
        os.makedirs(plots_dir, exist_ok=True)
        path = os.path.join(plots_dir, "feature_importance.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {path}")

    return fig


def evaluate_pipeline():
    logger.info("=" * 60)
    logger.info("Starting Evaluation Pipeline")
    logger.info("=" * 60)

    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_pipeline(df, fit=False)

    artifacts = joblib.load(get_model_path())
    model = artifacts["model"]
    model_name = artifacts["model_name"]

    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)

    logger.info(f"\nEvaluation Results for {model_name}:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    comparison = ""
    if "results" in artifacts:
        comparison = "\nModel Comparison (Test R²):\n"
        for name, score in sorted(
            artifacts["results"].items(), key=lambda x: x[1], reverse=True
        ):
            comparison += f"  {name:35s} R² = {score:.4f}\n"

    if "cv_results" in artifacts:
        comparison += "\nModel Comparison (CV R²):\n"
        for name, score in sorted(
            artifacts["cv_results"].items(), key=lambda x: x[1], reverse=True
        ):
            comparison += f"  {name:35s} CV R² = {score:.4f}\n"

    save_report(metrics, model_name, comparison)
    plot_actual_vs_predicted(y_test, y_pred)
    plot_residuals(y_test, y_pred)

    feature_names = artifacts.get("feature_names")
    plot_feature_importance(model, feature_names)

    plt.close("all")
    logger.info("Evaluation complete. Check outputs/plots/ and outputs/reports/")
    return metrics


if __name__ == "__main__":
    evaluate_pipeline()
