# End-to-End House Price Prediction Project
### Created by: Souradeep Ghosh

This repository contains an end-to-end machine learning project for predicting house prices. It includes data preprocessing, exploratory data analysis, feature engineering, training and evaluation of multiple regression models, saved model artifacts, and a Streamlit web app for real-time price prediction.

## Features

- Data preprocessing pipeline for missing values, categorical encoding, scaling, and feature preparation.
- Model training and comparison across Linear Regression, Ridge, Lasso, Decision Tree, K-Nearest Neighbors, and Random Forest.
- Evaluation using R2 score, MAE, RMSE, residual analysis, actual-vs-predicted plots, and feature importance.
- Streamlit application (`app.py`) for entering house details and receiving predictions from trained models.
- Saved preprocessing and model artifacts under `saved_models/` for reproducible inference.

## Project Workflow

The project follows a standard machine learning workflow from raw data analysis to model deployment.

```mermaid
flowchart TD
    A[House Data CSV] --> B[Data Cleaning]
    B --> C[Missing Value Imputation]
    C --> D[Outlier Treatment]
    D --> E[Feature Engineering]
    E --> F[Train-Test Split]
    F --> G[Train Regression Models]
    G --> H[Evaluate R2, MAE, RMSE]
    H --> I[Select Best Model]
    I --> J[Save Models and Preprocessors]
    J --> K[Streamlit Prediction App]
```

## 1. Exploratory Data Analysis

The first stage analyzes the dataset structure, missing values, price distribution, feature relationships, and correlations.

### Missing Values Heatmap

The missing-value heatmap highlights incomplete columns such as `Bathrooms`, `YearBuilt`, `Condition`, `Garage`, and `Price`, which are handled during preprocessing.

![Missing Values Heatmap](Docs-20250828T134848Z-1-001/Docs/Figure_1.png)

### Price Distribution

The target variable shows a right-skewed distribution, with most properties concentrated at lower prices and a long tail of expensive houses.

![Price Distribution](Docs-20250828T134848Z-1-001/Docs/Figure_7.png)

### Correlation Heatmap

The correlation heatmap shows how numeric and encoded features relate to the final house price. `Area`, `Bedrooms`, and `Bathrooms` are among the stronger predictors.

![Correlation Heatmap](Docs-20250828T134848Z-1-001/Docs/Figure_5.png)

### Feature vs. Price Relationships

Scatter plots were used to inspect the relationship between major features and `Price`.

![Feature vs Price Scatter Plots](Docs-20250828T134848Z-1-001/Docs/Figure_6.png)

## 2. Data Preprocessing

The preprocessing stage prepares the dataset for machine learning by fixing missing data, treating outliers, encoding categorical variables, and scaling numerical features.

### Missing Value Imputation

Numerical missing values are filled using statistical imputation, while categorical values are handled using the most suitable category-based strategy.

![Missing Value Imputation](Docs-20250828T134848Z-1-001/Docs/Figure_2.png)

### Outlier Detection and Treatment

Boxplots were used to detect outliers in important fields such as `Area` and `Price`. Extreme values were treated to improve model stability.

![Initial Outlier Analysis](Docs-20250828T134848Z-1-001/Docs/Figure_3.png)

![Outlier Treatment](Docs-20250828T134848Z-1-001/Docs/Figure_4.png)

## 3. Model Training and Evaluation

Six regression models were trained and compared:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- K-Nearest Neighbors Regressor
- Random Forest Regressor

The Random Forest model performed best in the saved analysis, with an R2 score around `0.89` and lower prediction error compared with the other models.

### Model Performance Comparison

![Model Performance Comparison](Docs-20250828T134848Z-1-001/Docs/Figure_8.png)

### Actual vs. Predicted Values

The actual-vs-predicted plot shows how closely the Random Forest predictions align with real prices.

![Actual vs Predicted Random Forest](Docs-20250828T134848Z-1-001/Docs/Figure_10.png)

## 4. Model Diagnostics and Interpretation

Diagnostics were used to understand model reliability and feature impact.

### Residual Analysis

Residual plots help identify whether prediction errors are randomly distributed or show model bias.

![Residual Plots](Docs-20250828T134848Z-1-001/Docs/Figure_9.png)

### Random Forest Feature Importance

The Random Forest model identifies `Area` as the most influential feature, followed by property structure and condition-related inputs.

![Random Forest Feature Importance](Docs-20250828T134848Z-1-001/Docs/Figure_11.png)

### Linear Model Coefficients

Coefficient plots compare how Linear Regression, Ridge, and Lasso assign weight to each feature.

![Linear Model Coefficients](Docs-20250828T134848Z-1-001/Docs/Figure_12.png)

## Repository Structure

```text
house-price-predictor/
|-- app.py
|-- mlCode.py
|-- house_data.csv
|-- requirements.txt
|-- saved_models/
|   |-- random_forest_model.pkl
|   |-- knn_model.pkl
|   |-- scaler.pkl
|   |-- imputer.pkl
|   |-- label_encoders.pkl
|   |-- feature_names.pkl
|   `-- other trained model artifacts
`-- Docs-20250828T134848Z-1-001/
    `-- Docs/
        |-- docs(ML only).md
        `-- Figure_1.png ... Figure_12.png
```

## How to Run

1. Clone the repository:

```powershell
git clone https://github.com/SHANip9/house-price-predictor.git
cd house-price-predictor
```

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Run the training pipeline:

```powershell
python mlCode.py
```

4. Run the Streamlit app:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal to use the prediction interface.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Pickle for saved model artifacts

## About

This project demonstrates a complete machine learning workflow for house price prediction, including data analysis, preprocessing, model comparison, saved inference artifacts, and an interactive Streamlit-based prediction app.
