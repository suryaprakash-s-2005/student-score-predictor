import pandas as pd
import numpy as np
from src.preprocess import clean_data, cap_outliers, engineer_features, split_data


def test_clean_data_fills_missing_categoricals():
    df = pd.DataFrame({
        "Hours_Studied": [10, 20, 15],
        "Parental_Involvement": ["Low", None, "High"],
        "Access_to_Resources": ["Medium", "High", None],
        "Exam_Score": [60, 70, 80],
    })
    result = clean_data(df)
    cat_missing = result[["Parental_Involvement", "Access_to_Resources"]].isnull().sum().sum()
    assert cat_missing == 0


def test_cap_outliers_returns_same_shape():
    df = pd.DataFrame({
        "Hours_Studied": [1, 20, 100],
        "Attendance": [60, 85, 100],
        "Exam_Score": [60, 70, 80],
    })
    result = cap_outliers(df)
    assert result.shape == df.shape


def test_engineer_features_adds_columns():
    df = pd.DataFrame({
        "Hours_Studied": [10, 20],
        "Attendance": [80, 90],
        "Previous_Scores": [70, 80],
        "Sleep_Hours": [7, 6],
        "Tutoring_Sessions": [2, 0],
        "Physical_Activity": [3, 5],
        "Parental_Involvement": ["High", "Medium"],
        "Parental_Education_Level": ["College", "High School"],
        "Access_to_Resources": ["High", "Medium"],
        "Internet_Access": ["Yes", "No"],
        "Motivation_Level": ["High", "Medium"],
        "Exam_Score": [75, 65],
    })
    result = engineer_features(df)
    expected_eng = [
        "Study_Efficiency", "Attendance_Product", "Sleep_Study_Balance",
        "Support_Index", "Resource_Access", "Engagement_Score",
        "Motivation_Involvement_Interaction", "Hours_Tutoring_Interaction",
        "Attendance_Score_Interaction", "Sleep_Deficit",
        "Involvement_Resource_Interaction", "Study_Consistency",
    ]
    for col in expected_eng:
        assert col in result.columns, f"Missing engineered feature: {col}"


def test_split_data_preserves_ratio():
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series(range(100))
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    assert len(X_train) == 80
    assert len(X_test) == 20
