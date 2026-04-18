# AI-Powered Breast Cancer Prediction System

An end-to-end, production-ready machine learning project with a premium Streamlit interface for breast cancer prediction.

> Educational/demo note: This project is **not** a medical device and must not be used for clinical diagnosis. It is intended for learning, visualization, and prototype demonstration only.

## Features (What’s included)

- Data pipeline
  - Loads dataset from a URL (configurable)
  - Cleans irrelevant columns (like `id` and empty columns)
  - Encodes target variable (`M`=1, `B`=0)
  - Exploratory data analysis (target distribution, correlation heatmap, feature relationships)
  - Feature scaling via `StandardScaler`
- Model development
  - Trains and evaluates:
    - Logistic Regression
    - Random Forest
    - Support Vector Machine (RBF)
  - For each model:
    - Accuracy
    - Confusion Matrix
    - Precision / Recall / F1-score
  - Selects the best model by **F1-score (Malignant)**
  - Saves final `model.pkl` and `scaler.pkl` with `pickle`
- Model interpretation
  - Coefficients for Logistic Regression
  - Feature importance for tree-based models
- Prediction engine
  - Inference function scales input automatically and returns a clear:
    - **Malignant (Cancerous)** (red)
    - **Benign (Non-Cancerous)** (green)
- Premium UI (Streamlit)
  - Dark theme (`#0e0e0e`) with cream text (`#f5f5dc`) and red accents (`#b22222`)
  - Medical-style banner + prediction illustration images
  - Sidebar navigation
  - Dashboard charts embedded inside the UI
  - Responsive multi-column input layout for all 30 features

## Dataset

Default dataset URL is YBI Foundation `Cancer.csv`:
- URL: `https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Cancer.csv`

Dataset encoding:
- `diagnosis`: `M` (malignant) -> `1`
- `diagnosis`: `B` (benign) -> `0`

## Project Structure

- `data/` (optional place for local dataset caching)
- `src/`
  - `src/preprocessing/` (loading, cleaning, scaling)
  - `src/training/` (training + evaluation + artifact generation)
  - `src/interpretation/` (plots for coefficients/importances)
  - `src/prediction/` (inference)
  - `src/config.py` (colors, dataset defaults, feature descriptions)
- `model/` (saved `model.pkl`, `scaler.pkl`, EDA images, metrics)
- `app/` (Streamlit UI)

## How to Train the Model

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Train and generate artifacts (model + plots + metrics):
   - `python -m src.training.train --data-url <DATA_URL>`

If you omit `--data-url`, it uses the default UCI dataset URL.

Optional advanced flags:
- `--tune` (lightweight Random Forest hyperparameter tuning)
- `--cv` (cross-validation on the training set)

After training, you will get:
- `model/model.pkl`
- `model/scaler.pkl`
- `model/feature_names.json`
- `model/metrics.json`
- `model/eda/*.png`
- `model/eda/feature_importance.png`

## How to Run the Streamlit App

Run:
- `streamlit run app/streamlit_app.py`

Open the URL shown in your terminal.

## UI Screenshots

Placeholders (capture after first training + first app run):
- Screenshot 1: Predict page with dark medical UI theme
- Screenshot 2: Dashboard page with correlation heatmap + feature importance
- Screenshot 3: Model Performance page with model metrics and confusion matrices

## Model Performance

After running training, the exact results are stored in `model/metrics.json` and automatically displayed in the app.

