import numpy as np
import pandas as pd
import joblib
from src.utils import (
    setup_logging,
    get_model_path,
    get_encoder_path,
    get_scaler_path,
    ORDINAL_CATEGORIES,
    NOMINAL_CATEGORIES,
)
from src.preprocess import engineer_features

logger = setup_logging("predict")


def validate_inputs(
    study_hours: float,
    attendance: float,
    previous_score: float,
    sleep_hours: float,
    tutoring_sessions: float = 0,
    physical_activity: float = 3,
    extracurricular_activities: str = "No",
    parental_involvement: str = "Medium",
    access_to_resources: str = "Medium",
    motivation_level: str = "Medium",
    internet_access: str = "Yes",
    family_income: str = "Medium",
    teacher_quality: str = "Medium",
    school_type: str = "Public",
    peer_influence: str = "Positive",
    learning_disabilities: str = "No",
    parental_education_level: str = "College",
    distance_from_home: str = "Moderate",
    gender: str = "Male",
) -> dict:
    errors = []
    if not (0 <= study_hours <= 168):
        errors.append(f"Study hours must be 0-168, got {study_hours}")
    if not (0 <= attendance <= 100):
        errors.append(f"Attendance must be 0-100, got {attendance}")
    if not (0 <= previous_score <= 100):
        errors.append(f"Previous score must be 0-100, got {previous_score}")
    if sleep_hours is not None and not (0 <= sleep_hours <= 24):
        errors.append(f"Sleep hours must be 0-24, got {sleep_hours}")
    if not (0 <= tutoring_sessions <= 50):
        errors.append(f"Tutoring sessions must be 0-50, got {tutoring_sessions}")
    if not (0 <= physical_activity <= 168):
        errors.append(f"Physical activity must be 0-168, got {physical_activity}")

    if errors:
        raise ValueError("\n".join(errors))

    return {
        "Hours_Studied": float(study_hours),
        "Attendance": float(attendance),
        "Previous_Scores": float(previous_score),
        "Sleep_Hours": float(sleep_hours),
        "Tutoring_Sessions": float(tutoring_sessions),
        "Physical_Activity": float(physical_activity),
        "Extracurricular_Activities": extracurricular_activities,
        "Parental_Involvement": parental_involvement,
        "Access_to_Resources": access_to_resources,
        "Motivation_Level": motivation_level,
        "Internet_Access": internet_access,
        "Family_Income": family_income,
        "Teacher_Quality": teacher_quality,
        "School_Type": school_type,
        "Peer_Influence": peer_influence,
        "Learning_Disabilities": learning_disabilities,
        "Parental_Education_Level": parental_education_level,
        "Distance_from_Home": distance_from_home,
        "Gender": gender,
    }


def predict_score(**kwargs) -> dict:
    try:
        artifacts = joblib.load(get_model_path())
    except FileNotFoundError:
        raise FileNotFoundError(
            "Model not found. Run 'python src/train_pipeline.py' first to train and save the model."
        )

    model = artifacts["model"]
    model_name = artifacts["model_name"]
    training_results = artifacts.get("results", {})

    validated = validate_inputs(**kwargs)

    input_df = pd.DataFrame([validated])

    input_df = engineer_features(input_df)

    ordinal_encoder = joblib.load(get_encoder_path().replace(".pkl", "_ordinal.pkl"))
    onehot_encoder = joblib.load(get_encoder_path().replace(".pkl", "_onehot.pkl"))
    scaler = joblib.load(get_scaler_path())

    ordinal_cols = [c for c in ORDINAL_CATEGORIES if c in input_df.columns]
    if ordinal_cols:
        input_df[ordinal_cols] = ordinal_encoder.transform(input_df[ordinal_cols])

    nominal_cols = [c for c in NOMINAL_CATEGORIES if c in input_df.columns]
    if nominal_cols:
        encoded = onehot_encoder.transform(input_df[nominal_cols])
        oh_feature_names = onehot_encoder.get_feature_names_out(nominal_cols)
        encoded_df = pd.DataFrame(
            encoded,
            columns=oh_feature_names,
            index=input_df.index,
        )
        input_df = pd.concat(
            [input_df.drop(columns=nominal_cols), encoded_df], axis=1
        )

    input_df = input_df.astype(float)

    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        missing = set(expected_features) - set(input_df.columns)
        if missing:
            for col in missing:
                input_df[col] = 0
        input_df = input_df[expected_features]

    input_scaled = pd.DataFrame(
        scaler.transform(input_df),
        columns=input_df.columns,
    )

    prediction = model.predict(input_scaled)[0]
    prediction = round(float(prediction), 2)

    confidence_interval = None
    try:
        predictions = []
        n_iterations = 100

        if hasattr(model, "estimators_"):
            tree_preds = np.array([tree.predict(input_scaled) for tree in model.estimators_])
            predictions = tree_preds
        else:
            noise_scale = 0.05
            for _ in range(n_iterations):
                X_noisy = input_scaled + np.random.normal(0, noise_scale, input_scaled.shape)
                predictions.append(model.predict(X_noisy)[0])
            predictions = np.array(predictions)

        if len(predictions) > 1:
            std_dev = float(predictions.std())
            ci_lower = round(prediction - 1.96 * std_dev, 2)
            ci_upper = round(prediction + 1.96 * std_dev, 2)
            confidence_interval = (ci_lower, ci_upper)
    except Exception as e:
        logger.debug(f"Could not compute confidence interval: {e}")

    if model_name in training_results:
        r2 = round(training_results[model_name], 4)
    else:
        r2 = None

    result = {
        "predicted_score": prediction,
        "model_used": model_name,
        "r2_score": r2,
        "confidence_interval_95": confidence_interval,
    }

    return result


if __name__ == "__main__":
    result = predict_score(
        study_hours=20,
        attendance=85,
        previous_score=75,
        sleep_hours=7,
    )
    print(f"Predicted Exam Score: {result['predicted_score']}")
    print(f"Model: {result['model_used']}")
    if result.get("confidence_interval_95"):
        print(f"95% CI: {result['confidence_interval_95']}")
