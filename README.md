# 📚 Student Exam Score Predictor

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning system that predicts a student's exam score based on academic and behavioral factors. This project demonstrates the complete ML workflow from data acquisition to deployment.

---

## 🎯 Project Overview

Predicting student performance is a critical task in education. This project builds a regression model that accurately predicts exam scores using factors like study habits, attendance, previous scores, and more.

**Dataset:** [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) (Kaggle)  
**Records:** 6,607 students | **Features:** 20 (9 numerical, 11 categorical) + 12 engineered  
**Target:** Exam Score (55–101)

---

## ✨ Features

- ✅ Complete **end-to-end ML pipeline** (data → model → deployment)
- ✅ **12 engineered features** for improved prediction accuracy
- ✅ **2 models** compared: Linear Regression, Random Forest
- ✅ **Automatic model selection** based on R² score
- ✅ **Interactive Streamlit web app** for real-time predictions
- ✅ **95% confidence intervals** with predictions
- ✅ **Feature importance analysis** showing what drives performance
- ✅ **Comprehensive EDA** with visualizations
- ✅ **Beginner-friendly Jupyter notebooks** with detailed explanations
- ✅ **Production-ready** modular code with type hints and docstrings

---

## 🏗 Project Structure

```
student-score-predictor/
├── data/
│   ├── raw/                          # Original Kaggle dataset
│   └── student_scores.csv            # Cleaned + feature-engineered dataset
│
├── models/
│   ├── score_model.pkl               # Trained best model
│   ├── label_encoders_ordinal.pkl    # Ordinal encoder
│   ├── label_encoders_onehot.pkl     # One-hot encoder
│   └── scaler.pkl                    # Standard scaler
│
├── outputs/
│   ├── plots/                        # All visualizations (PNG)
│   └── reports/                      # Evaluation reports (TXT)
│
├── notebooks/
│   ├── exploratory_analysis.ipynb    # Full EDA notebook
│   └── student_score_predictor_complete_walkthrough.ipynb  # ML walkthrough
│
├── src/
│   ├── data_loader.py               # Dataset loading & downloading
│   ├── preprocess.py                 # Cleaning, encoding, feature engineering
│   ├── train.py                      # Model training & selection
│   ├── evaluate.py                   # Evaluation & visualization
│   ├── predict.py                    # Prediction module
│   ├── utils.py                      # Shared utilities & constants
│   └── train_pipeline.py            # Orchestrates full pipeline
│
├── app.py                            # Streamlit web application
├── requirements.txt                  # Python dependencies
├── dataset_download.md               # Dataset download guide
├── README.md                         # This file
├── .gitignore
└── LICENSE
```

---

## 🚀 Installation

### Prerequisites

- Python 3.11 or higher
- pip (Python package manager)

### Step 1: Clone the Repository

```bash
git clone https://github.com/suryaprakash-s-2005/student-score-predictor.git
cd student-score-predictor
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download the Dataset

**Option A — Automatic (recommended):**

```python
python -c "from src.data_loader import download_dataset; download_dataset()"
```

**Option B — Manual:** Follow [dataset_download.md](dataset_download.md) for Kaggle API setup.

---

## 📊 Usage

### Run the Complete Pipeline

Train models, evaluate performance, and save artifacts:

```bash
python src/train_pipeline.py
```

This will:
1. Load and clean the dataset
2. Engineer 12 new features
3. Train Linear Regression with optional Random Forest tuning
4. Select the best model (based on R²)
5. Generate evaluation plots and reports
6. Save the model and preprocessing artifacts

### Run Individual Components

```bash
# Train only
python src/train.py

# Evaluate only (after training)
python src/evaluate.py

# Test prediction
python src/predict.py
```

### Launch Streamlit App

```bash
streamlit run app.py
```

---

## 🤖 Models & Performance

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| **Linear Regression** | **0.7685** | **1.8090** | **0.4546** |
| Random Forest | 0.6773 | — | — |

**Linear Regression** was selected as the best model with an R² of **0.7685**, meaning it explains ~77% of the variance in exam scores.

### Top Predictive Features

1. **Previous_Scores** — strongest predictor
2. **Hours_Studied** — significant positive impact
3. **Attendance** — moderate positive impact
4. **Study_Efficiency** (engineered) — score per study hour
5. **Support_Index** (engineered) — academic support composite

---

## 🔧 Feature Engineering

Twelve custom features were engineered to improve model performance:

| Feature | Formula | Purpose |
|---------|---------|---------|
| Study_Efficiency | Previous_Scores / Hours_Studied | Score yield per study hour |
| Attendance_Product | Attendance × Hours_Studied / 100 | Study-attendance interaction |
| Sleep_Study_Balance | Sleep_Hours / (Hours_Studied/7) | Burnout risk indicator |
| Support_Index | ParentalInv + Tutoring + ParentalEdu | Composite academic support |
| Resource_Access | Access_to_Resources + Internet_Access | Material resource availability |
| Engagement_Score | (Att/100)×(1+Tut/10) − PhysAct/10 | Engagement vs distraction |
| Motivation_Involvement | Motivation × Parental_Involvement | Synergy effect |
| Hours_Tutoring_Interaction | Hours_Studied × (Tutoring_Sessions + 1) | Combined study-tutoring effect |
| Attendance_Score_Interaction | Attendance / 100 × Previous_Scores | How attendance amplifies prior scores |
| Sleep_Deficit | max(0, 7 − Sleep_Hours) | Sleep deprivation measure |
| Involvement_Resource_Interaction | Parental_Involvement × Access_to_Resources | Combined support-resource effect |
| Study_Consistency | Attendance / (Hours_Studied + 1) | Regularity of study effort |

---

## 📓 Notebooks

### 1. `exploratory_analysis.ipynb`

Comprehensive EDA with:
- Data overview, stats, missing values
- Correlation heatmaps and pairplots
- Distribution analysis (histograms, boxplots)
- Feature-target relationship analysis
- Outlier detection
- Engineered feature validation

### 2. `student_score_predictor_complete_walkthrough.ipynb`

A **16-section beginner-friendly** walkthrough covering:
- ML concepts explained simply
- Step-by-step code with explanations
- Complete model training and comparison
- Prediction on new data
- Results interpretation

---

## 📸 Screenshots

*Coming soon — run `streamlit run app.py` to see the live interface.*

---

## 🌟 Future Improvements

- [ ] Deep learning with TensorFlow/PyTorch
- [ ] Cloud deployment (AWS/GCP/Azure)
- [ ] CI/CD pipeline with GitHub Actions
- [ ] API endpoint with FastAPI
- [ ] Additional data sources integration
- [ ] A/B testing framework for model updates

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- Dataset by [Lai Nguyễn](https://www.kaggle.com/lainguyn123) on Kaggle
- Built with [scikit-learn](https://scikit-learn.org/) and [Streamlit](https://streamlit.io/)

---

<div align="center">
  <b>⭐ If you find this project useful, please consider giving it a star!</b>
</div>
