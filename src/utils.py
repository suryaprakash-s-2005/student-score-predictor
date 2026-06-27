import os
import logging
from datetime import datetime


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_logging(name: str, log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if log_file:
        log_dir = os.path.join(PROJECT_ROOT, "logs")
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, log_file))
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def ensure_dirs() -> None:
    dirs = [
        os.path.join(PROJECT_ROOT, "data", "raw"),
        os.path.join(PROJECT_ROOT, "data"),
        os.path.join(PROJECT_ROOT, "models"),
        os.path.join(PROJECT_ROOT, "outputs", "plots"),
        os.path.join(PROJECT_ROOT, "outputs", "reports"),
        os.path.join(PROJECT_ROOT, "logs"),
        os.path.join(PROJECT_ROOT, "tests"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def get_data_path() -> str:
    return os.path.join(PROJECT_ROOT, "data", "raw", "StudentPerformanceFactors.csv")


def get_processed_path() -> str:
    return os.path.join(PROJECT_ROOT, "data", "student_scores.csv")


def get_model_path() -> str:
    return os.path.join(PROJECT_ROOT, "models", "score_model.pkl")


def get_encoder_path() -> str:
    return os.path.join(PROJECT_ROOT, "models", "label_encoders.pkl")


def get_scaler_path() -> str:
    return os.path.join(PROJECT_ROOT, "models", "scaler.pkl")


def get_plots_dir() -> str:
    return os.path.join(PROJECT_ROOT, "outputs", "plots")


def get_reports_dir() -> str:
    return os.path.join(PROJECT_ROOT, "outputs", "reports")


ORDINAL_CATEGORIES = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
}

NOMINAL_CATEGORIES = [
    "Extracurricular_Activities",
    "Internet_Access",
    "School_Type",
    "Peer_Influence",
    "Learning_Disabilities",
    "Gender",
    "Parental_Education_Level",
    "Distance_from_Home",
]

TARGET = "Exam_Score"

NUMERICAL_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
]

ENGINEERED_FEATURES = [
    "Study_Efficiency",
    "Attendance_Product",
    "Sleep_Study_Balance",
    "Support_Index",
    "Resource_Access",
    "Engagement_Score",
    "Motivation_Involvement_Interaction",
]

NEW_ENGINEERED_FEATURES = [
    "Hours_Tutoring_Interaction",
    "Attendance_Score_Interaction",
    "Sleep_Deficit",
    "Involvement_Resource_Interaction",
    "Study_Consistency",
]

ALL_ENGINEERED_FEATURES = ENGINEERED_FEATURES + NEW_ENGINEERED_FEATURES

ORDINAL_MAP = {"Low": 1, "Medium": 2, "High": 3}
ORDINAL_MAP_EDU = {"High School": 1, "College": 2, "Postgraduate": 3}
RESOURCE_MAP = {"Low": 0, "Medium": 1, "High": 2}

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

OUTLIER_IQR_MULTIPLIER = 1.5
OUTLIER_CAPPING = True

TUNE_ITERATIONS = 15
TUNE_CV = 2

RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}



