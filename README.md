# House Price Predictor

Streamlit web app for estimating house prices using trained machine learning models.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Matplotlib, Seaborn

## Features

- Trains and compares regression models including Linear Regression, Ridge, Lasso, Decision Tree, KNN, and Random Forest.
- Saves trained preprocessing components and model files under `saved_models/`.
- Provides a Streamlit interface for entering house details and viewing real-time predictions.

## Run Locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```
