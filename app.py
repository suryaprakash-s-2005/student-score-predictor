import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from src.predict import predict_score
from src.utils import get_model_path, get_plots_dir, get_reports_dir

st.set_page_config(
    page_title="Student Exam Score Predictor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model_artifacts():
    artifacts = joblib.load(get_model_path())
    return artifacts


@st.cache_data(ttl=3600)
def load_feature_importance():
    if not os.path.exists(get_model_path()):
        return None, None
    try:
        artifacts = load_model_artifacts()
    except Exception:
        return None, None
    model = artifacts["model"]
    if hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        title = "Feature Importance (Linear Regression)"
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "Feature Importance (Random Forest)"
    else:
        return None, None
    if importances.ndim > 1:
        importances = importances.ravel()
    feature_names = artifacts.get("feature_names")
    if feature_names is None or len(feature_names) != len(importances):
        feature_names = [f"Feature_{i}" for i in range(len(importances))]
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=True).tail(10)
    return imp_df, title


@st.cache_data(ttl=3600)
def load_evaluation_report():
    report_path = os.path.join(get_reports_dir(), "evaluation_report.txt")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            return f.read()
    return None


# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/books.png", width=80)
    st.title("📚 Student Exam Score Predictor")
    st.markdown("---")

    st.subheader("📖 Project Overview")
    st.markdown(
        """
    An end-to-end Machine Learning system that predicts a student's exam score
    using academic and behavioral factors.

    **ML Workflow:**
    1. Data Acquisition & Cleaning
    2. Exploratory Data Analysis
    3. Feature Engineering
    4. Model Training & Comparison
    5. Evaluation & Persistence
    6. Prediction Pipeline
    """
    )

    st.subheader("📊 Dataset Details")
    st.markdown(
        """
    **Source:** [Kaggle - Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)

    **Records:** 6,607 students  
    **Features:** 20 + 12 engineered  
    **Target:** Exam Score (55–101)
    """
    )

    st.subheader("🤖 Model Information")

    try:
        artifacts = load_model_artifacts()
        model_name = artifacts["model_name"]
        results = artifacts.get("results", {})
        best_r2 = results.get(model_name, "N/A")

        st.markdown(f"**Best Model:** `{model_name}`")
        st.markdown(f"**R² Score:** `{best_r2}`")

        if results:
            st.markdown("**Model Comparison:**")
            for name, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
                st.markdown(f"- {name}: {score:.4f}")
    except Exception:
        st.warning("Model not found. Run `python src/train_pipeline.py` first.")

    st.subheader("📋 Instructions")
    st.markdown(
        """
    1. Enter student details in the input fields
    2. Click **Predict Score**
    3. View predicted exam score and confidence interval
    4. Explore feature importance below
    """
    )

    st.markdown("---")
    st.markdown("**Built with:** Python, scikit-learn, Streamlit")


# Main content
st.title("🎯 Student Exam Score Predictor")
st.markdown(
    "##### Predict a student's exam score based on their academic and behavioral profile"
)
st.markdown("---")

# Input form
col1, col2, col3 = st.columns(3)

with col1:
    study_hours = st.number_input(
        "📖 Study Hours (per week)",
        min_value=0.0,
        max_value=168.0,
        value=20.0,
        step=0.5,
        help="Total hours spent studying per week",
    )
    previous_score = st.number_input(
        "📝 Previous Score",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        step=0.5,
        help="Score from previous exams (0-100)",
    )
    tutoring_sessions = st.number_input(
        "👨‍🏫 Tutoring Sessions (per month)",
        min_value=0.0,
        max_value=50.0,
        value=2.0,
        step=1.0,
        help="Number of tutoring sessions attended per month",
    )

with col2:
    attendance = st.number_input(
        "📋 Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=85.0,
        step=1.0,
        help="Percentage of classes attended",
    )
    sleep_hours = st.number_input(
        "😴 Sleep Hours (per night)",
        min_value=0.0,
        max_value=24.0,
        value=7.0,
        step=0.5,
        help="Average hours of sleep per night",
    )
    physical_activity = st.number_input(
        "🏃 Physical Activity (hrs/week)",
        min_value=0.0,
        max_value=168.0,
        value=3.0,
        step=0.5,
        help="Hours of physical activity per week",
    )

with col3:
    parental_involvement = st.selectbox(
        "👪 Parental Involvement",
        ["Low", "Medium", "High"],
        index=1,
        help="Level of parental involvement in education",
    )
    motivation_level = st.selectbox(
        "🔥 Motivation Level",
        ["Low", "Medium", "High"],
        index=1,
        help="Student's motivation level",
    )
    access_to_resources = st.selectbox(
        "💻 Access to Resources",
        ["Low", "Medium", "High"],
        index=1,
        help="Availability of educational resources",
    )

with col1:
    internet_access = st.selectbox(
        "🌐 Internet Access",
        ["Yes", "No"],
        index=0,
    )
    school_type = st.selectbox(
        "🏫 School Type",
        ["Public", "Private"],
        index=0,
    )

with col2:
    family_income = st.selectbox(
        "💰 Family Income",
        ["Low", "Medium", "High"],
        index=1,
    )
    teacher_quality = st.selectbox(
        "👨‍🏫 Teacher Quality",
        ["Low", "Medium", "High"],
        index=1,
    )

with col3:
    peer_influence = st.selectbox(
        "👥 Peer Influence",
        ["Positive", "Neutral", "Negative"],
        index=0,
    )
    gender = st.selectbox(
        "⚧ Gender",
        ["Male", "Female"],
        index=0,
    )

with col1:
    learning_disabilities = st.selectbox(
        "🧠 Learning Disabilities",
        ["No", "Yes"],
        index=0,
    )

with col2:
    parental_education = st.selectbox(
        "🎓 Parental Education",
        ["High School", "College", "Postgraduate"],
        index=1,
    )

with col3:
    distance_from_home = st.selectbox(
        "📍 Distance from Home",
        ["Near", "Moderate", "Far"],
        index=1,
    )

st.markdown("---")

# Action buttons
btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])

with btn_col2:
    predict_button = st.button("🎯 Predict Score", type="primary", use_container_width=True)

with btn_col1:
    if st.button("📋 Load Sample", use_container_width=True):
        st.session_state["sample_loaded"] = True

with btn_col3:
    if st.button("🔄 Reset", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Handle sample load
if st.session_state.get("sample_loaded"):
    st.info(
        "Sample student loaded: 25 study hrs, 92% attendance, 82 prev score, "
        "7 hrs sleep, High motivation"
    )

# Prediction
if predict_button:
    try:
        with st.spinner("Calculating predicted score..."):
            result = predict_score(
                study_hours=study_hours,
                attendance=attendance,
                previous_score=previous_score,
                sleep_hours=sleep_hours,
                tutoring_sessions=tutoring_sessions,
                physical_activity=physical_activity,
                extracurricular_activities="No",
                parental_involvement=parental_involvement,
                access_to_resources=access_to_resources,
                motivation_level=motivation_level,
                internet_access=internet_access,
                family_income=family_income,
                teacher_quality=teacher_quality,
                school_type=school_type,
                peer_influence=peer_influence,
                learning_disabilities=learning_disabilities,
                parental_education_level=parental_education,
                distance_from_home=distance_from_home,
                gender=gender,
            )

        # Display results
        st.markdown("---")
        st.subheader("📊 Prediction Results")

        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            score = result["predicted_score"]
            st.metric(
                label="🎯 Predicted Exam Score",
                value=f"{score:.1f}",
                delta=None,
            )

        with res_col2:
            ci = result.get("confidence_interval_95")
            if ci:
                st.metric(
                    label="📏 95% Confidence Interval",
                    value=f"[{ci[0]:.1f}, {ci[1]:.1f}]",
                )
            else:
                st.metric(label="📏 Confidence", value="N/A")

        with res_col3:
            r2 = result.get("r2_score")
            if r2:
                st.metric(
                    label="📈 Model R² Score",
                    value=f"{r2:.4f}",
                )

        st.markdown("**Model used:** " + result["model_used"])

        # Score interpretation
        score_val = result["predicted_score"]
        if score_val >= 75:
            st.success("🌟 **Excellent!** This student is predicted to perform very well.")
        elif score_val >= 65:
            st.info("👍 **Good.** This student is on track for a decent performance.")
        elif score_val >= 55:
            st.warning("⚠️ **Needs Improvement.** Consider additional academic support.")
        else:
            st.error("🚨 **At Risk.** Immediate intervention recommended.")

    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        st.info("Make sure you've run `python src/train_pipeline.py` to train the model first.")

# Evaluation Report
st.markdown("---")
st.subheader("📊 Evaluation Report")

report_content = load_evaluation_report()
if report_content:
    with st.expander("View Model Evaluation Report", expanded=False):
        st.code(report_content, language="text")
else:
    st.info(
        "Evaluation report not found. Run `python src/train_pipeline.py` "
        "to train the model and generate the report."
    )

# Visualizations
st.markdown("---")
st.subheader("📈 Visualizations")

plots_dir = get_plots_dir()
plots_exist = os.path.exists(plots_dir) and any(
    f.endswith(".png") for f in os.listdir(plots_dir)
)

eda_plots = [
    ("missing_values.png", "Missing Values Analysis",
     "Visualization of missing data patterns in the dataset"),
    ("correlation_heatmap.png", "Correlation Heatmap",
     "Correlation matrix showing relationships between numerical features"),
    ("target_distribution.png", "Target Distribution",
     "Distribution of exam scores across the dataset"),
    ("distribution_plots.png", "Feature Distributions",
     "Distribution plots for all numerical features"),
    ("boxplots.png", "Boxplots (Outlier Analysis)",
     "Boxplots showing outliers in numerical features"),
    ("scatterplots.png", "Scatterplots",
     "Scatterplots of numerical features vs exam score"),
    ("categorical_vs_target.png", "Categorical Features vs Target",
     "Relationship between categorical features and exam scores"),
    ("pairplot.png", "Pairplot",
     "Pairwise relationships between key features"),
    ("engineered_features.png", "Engineered Features",
     "Analysis of the 12 engineered features"),
]

eval_plots = [
    ("actual_vs_predicted.png", "Actual vs Predicted",
     "Scatter plot comparing actual vs predicted exam scores"),
    ("residuals.png", "Residuals Analysis",
     "Residual plot, distribution, Q-Q plot, and order plot"),
]

tab1, tab2 = st.tabs(["🔍 Data Exploration", "📊 Model Evaluation"])

with tab1:
    if not plots_exist:
        st.info(
            "No plots found. Run `python src/train_pipeline.py` "
            "to train the model and generate visualizations."
        )
    else:
        for i in range(0, len(eda_plots), 2):
            cols = st.columns(2)
            for j, (filename, title, caption) in enumerate(eda_plots[i:i+2]):
                filepath = os.path.join(plots_dir, filename)
                if os.path.exists(filepath):
                    with cols[j]:
                        st.markdown(f"**{title}**")
                        st.image(filepath, use_container_width=True)
                        st.caption(caption)

with tab2:
    if not plots_exist:
        st.info(
            "No plots found. Run `python src/train_pipeline.py` "
            "to train the model and generate visualizations."
        )
    else:
        for i in range(0, len(eval_plots), 2):
            cols = st.columns(2)
            for j, (filename, title, caption) in enumerate(eval_plots[i:i+2]):
                filepath = os.path.join(plots_dir, filename)
                if os.path.exists(filepath):
                    with cols[j]:
                        st.markdown(f"**{title}**")
                        st.image(filepath, use_container_width=True)
                        st.caption(caption)

    st.markdown("---")
    st.markdown("##### 🔍 Feature Importance (Live)")

    imp_df, title = load_feature_importance()
    if imp_df is not None and not imp_df.empty:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(imp_df["Feature"], imp_df["Importance"], color="steelblue")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Feature importance visualization not available for this model.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Built using Python, scikit-learn, and Streamlit | "
    "Student Exam Score Predictor"
    "</div>",
    unsafe_allow_html=True,
)
