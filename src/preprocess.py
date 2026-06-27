import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
import joblib
from src.utils import (
    setup_logging,
    get_encoder_path,
    get_scaler_path,
    get_processed_path,
    ORDINAL_CATEGORIES,
    NOMINAL_CATEGORIES,
    NUMERICAL_FEATURES,
    ENGINEERED_FEATURES,
    NEW_ENGINEERED_FEATURES,
    ALL_ENGINEERED_FEATURES,
    TARGET,
    ORDINAL_MAP,
    ORDINAL_MAP_EDU,
    RESOURCE_MAP,
    TEST_SIZE,
    RANDOM_STATE,
    OUTLIER_IQR_MULTIPLIER,
    OUTLIER_CAPPING,
)

logger = setup_logging("preprocess")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"Initial shape: {df.shape}")
    logger.info(f"Missing values before: {df.isnull().sum().sum()}")

    df = df.copy()

    for col, cats in ORDINAL_CATEGORIES.items():
        if col in df.columns and df[col].dtype == "object":
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])
            else:
                df[col] = df[col].fillna(cats[1])

    for col in NOMINAL_CATEGORIES:
        if col in df.columns and df[col].dtype == "object":
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])
            else:
                df[col] = df[col].fillna("Unknown")

    logger.info(f"Missing values after: {df.isnull().sum().sum()}")
    return df


def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET in numeric_cols:
        numeric_cols.remove(TARGET)

    capped_count = 0
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - OUTLIER_IQR_MULTIPLIER * IQR
        upper = Q3 + OUTLIER_IQR_MULTIPLIER * IQR
        before = (df[col] < lower).sum() + (df[col] > upper).sum()
        df[col] = df[col].clip(lower, upper)
        capped_count += before

    logger.info(f"Outliers capped in {capped_count} cells across numeric columns")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Study_Efficiency"] = np.where(
        df["Hours_Studied"] > 0,
        df["Previous_Scores"] / df["Hours_Studied"],
        0,
    )

    df["Attendance_Product"] = df["Attendance"] * df["Hours_Studied"] / 100.0

    df["Sleep_Study_Balance"] = np.where(
        df["Hours_Studied"] > 0,
        df["Sleep_Hours"] / (df["Hours_Studied"] / 7.0),
        0,
    )

    ordinal_map_involve = {"Low": 1, "Medium": 2, "High": 3}
    ordinal_map_edu = {"High School": 1, "College": 2, "Postgraduate": 3}

    df["Support_Index"] = (
        df["Parental_Involvement"].map(ordinal_map_involve).fillna(1).astype(int)
        + pd.cut(df["Tutoring_Sessions"], bins=[-1, 2, 5, 100], labels=[1, 2, 3]).astype(int)
        + df["Parental_Education_Level"].map(ordinal_map_edu).fillna(1).astype(int)
    )

    df["Resource_Access"] = (
        df["Access_to_Resources"].map(RESOURCE_MAP).fillna(1)
        + df["Internet_Access"].map({"No": 0, "Yes": 1}).fillna(0)
    )

    df["Engagement_Score"] = (
        (df["Attendance"] / 100.0)
        * (1 + df["Tutoring_Sessions"] / 10.0)
        - df["Physical_Activity"] / 10.0
    )

    df["Motivation_Involvement_Interaction"] = (
        df["Motivation_Level"].map(ordinal_map_involve).fillna(1).astype(int)
        * df["Parental_Involvement"].map(ordinal_map_involve).fillna(1).astype(int)
    )

    df["Hours_Tutoring_Interaction"] = (
        df["Hours_Studied"] * (df["Tutoring_Sessions"] + 1)
    )

    df["Attendance_Score_Interaction"] = (
        df["Attendance"] / 100.0 * df["Previous_Scores"]
    )

    df["Sleep_Deficit"] = np.where(
        df["Sleep_Hours"] < 7,
        7 - df["Sleep_Hours"],
        0,
    )

    df["Involvement_Resource_Interaction"] = (
        df["Parental_Involvement"].map(ordinal_map_involve).fillna(1)
        * df["Access_to_Resources"].map(RESOURCE_MAP).fillna(1)
    )

    df["Study_Consistency"] = np.where(
        df["Hours_Studied"] > 0,
        df["Attendance"] / (df["Hours_Studied"] + 1),
        0,
    )

    logger.info(f"Engineered features added: {ALL_ENGINEERED_FEATURES}")
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    logger.info(f"Features: {X.shape[1]}, Target shape: {y.shape}")
    return X, y


def encode_categoricals(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    fit: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train = X_train.copy()
    X_test = X_test.copy()

    ordinal_encoder = OrdinalEncoder(
        categories=[cats for cats in ORDINAL_CATEGORIES.values()],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    ordinal_cols = list(ORDINAL_CATEGORIES.keys())
    ordinal_cols_present = [c for c in ordinal_cols if c in X_train.columns]

    nominal_cols_present = [c for c in NOMINAL_CATEGORIES if c in X_train.columns]
    onehot_encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
        drop="first",
    )

    scaler = StandardScaler()

    if fit:
        if ordinal_cols_present:
            X_train[ordinal_cols_present] = ordinal_encoder.fit_transform(
                X_train[ordinal_cols_present]
            )
            X_test[ordinal_cols_present] = ordinal_encoder.transform(
                X_test[ordinal_cols_present]
            )

        if nominal_cols_present:
            train_encoded = onehot_encoder.fit_transform(X_train[nominal_cols_present])
            test_encoded = onehot_encoder.transform(X_test[nominal_cols_present])
            oh_feature_names = onehot_encoder.get_feature_names_out(nominal_cols_present)
            train_encoded_df = pd.DataFrame(
                train_encoded,
                columns=oh_feature_names,
                index=X_train.index,
            )
            test_encoded_df = pd.DataFrame(
                test_encoded,
                columns=oh_feature_names,
                index=X_test.index,
            )
            X_train = pd.concat([X_train.drop(columns=nominal_cols_present), train_encoded_df], axis=1)
            X_test = pd.concat([X_test.drop(columns=nominal_cols_present), test_encoded_df], axis=1)

        X_train = X_train.astype(float)
        X_test = X_test.astype(float)
        scaler.fit(X_train)
        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train),
            columns=X_train.columns,
            index=X_train.index,
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index,
        )

        joblib.dump(ordinal_encoder, get_encoder_path().replace(".pkl", "_ordinal.pkl"))
        joblib.dump(onehot_encoder, get_encoder_path().replace(".pkl", "_onehot.pkl"))
        joblib.dump(scaler, get_scaler_path())
        logger.info("Encoders and scaler saved to models/")
    else:
        ordinal_encoder = joblib.load(get_encoder_path().replace(".pkl", "_ordinal.pkl"))
        onehot_encoder = joblib.load(get_encoder_path().replace(".pkl", "_onehot.pkl"))
        scaler = joblib.load(get_scaler_path())

        if ordinal_cols_present:
            X_train[ordinal_cols_present] = ordinal_encoder.transform(
                X_train[ordinal_cols_present]
            )
            X_test[ordinal_cols_present] = ordinal_encoder.transform(
                X_test[ordinal_cols_present]
            )

        if nominal_cols_present:
            train_encoded = onehot_encoder.transform(X_train[nominal_cols_present])
            test_encoded = onehot_encoder.transform(X_test[nominal_cols_present])
            oh_feature_names = onehot_encoder.get_feature_names_out(nominal_cols_present)
            train_encoded_df = pd.DataFrame(
                train_encoded,
                columns=oh_feature_names,
                index=X_train.index,
            )
            test_encoded_df = pd.DataFrame(
                test_encoded,
                columns=oh_feature_names,
                index=X_test.index,
            )
            X_train = pd.concat([X_train.drop(columns=nominal_cols_present), train_encoded_df], axis=1)
            X_test = pd.concat([X_test.drop(columns=nominal_cols_present), test_encoded_df], axis=1)

        X_train = X_train.astype(float)
        X_test = X_test.astype(float)
        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train),
            columns=X_train.columns,
            index=X_train.index,
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index,
        )

    logger.info(f"Encoded X_train: {X_train_scaled.shape}, X_test: {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(f"Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(
    df: pd.DataFrame,
    fit: bool = True,
    cap_outliers_flag: bool = OUTLIER_CAPPING,
) -> tuple:
    df_clean = clean_data(df)
    if cap_outliers_flag:
        df_clean = cap_outliers(df_clean)
    df_feat = engineer_features(df_clean)
    df_feat.to_csv(get_processed_path(), index=False)
    X, y = prepare_features(df_feat)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_enc, X_test_enc = encode_categoricals(X_train, X_test, fit=fit)
    return X_train_enc, X_test_enc, y_train, y_test
