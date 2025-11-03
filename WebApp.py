"""
Telecom Customer Churn Prediction Web App (Streamlit)

Description:
- This script creates a web application to predict customer churn for a telecom dataset.
- Functionality:
    - Batch prediction by uploading a CSV file containing customer data.
- The uploaded or input data is preprocessed to match the training dataset:
    - Missing values are handled (median for numeric, mode for categorical).
    - Categorical features are one-hot encoded.
    - Numerical features are scaled using the saved scaler.
    - Missing dummy columns from training are added with 0 values.
- Users can select a trained ML model (default is AdaBoost) to make predictions.
- Predictions are displayed in a table with:
    - Churn_Prediction: "Yes" or "No"
    - Churn_Probability: probability score

Returns:
- Displays a table of predictions in the web app.

Requirements:
- Streamlit
- Pandas
- Joblib
"""

import streamlit as st
import pandas as pd
from joblib import load

# Load Saved Objects
TrainedModels = load("TrainedModels.joblib")
Scaler = load("Scaler.joblib")
FeatureNames = load("FeatureNames.joblib")

# Streamlit App
st.title("Telecom Customer Churn Prediction")
st.write("Upload a CSV file with customer data to predict churn.")

#Upload CSV
UploadedFile = st.file_uploader("Upload CSV file", type="csv")
if UploadedFile is not None:
    DfTest = pd.read_csv(UploadedFile)
    st.write("Uploaded Data:")
    st.dataframe(DfTest.head())

    # PreProcess Uploaded Data
    if 'customerID' in DfTest.columns:
        DfTest = DfTest.drop('customerID', axis=1)

    for Col in DfTest.columns:
        if DfTest[Col].dtype == 'object':
            DfTest[Col] = DfTest[Col].fillna(DfTest[Col].mode()[0])
        else:
            DfTest[Col] = DfTest[Col].fillna(DfTest[Col].median())

    if 'TotalCharges' in DfTest.columns:
        DfTest['TotalCharges'] = pd.to_numeric(DfTest['TotalCharges'], errors='coerce')
        DfTest['TotalCharges'] = DfTest['TotalCharges'].fillna(DfTest['TotalCharges'].median())

        DfTest = pd.get_dummies(DfTest, drop_first=True, dtype=int)

    # Add Missing Columns From Training
    for Col in FeatureNames:
        if Col not in DfTest.columns:
            DfTest[Col] = 0
    DfTest = DfTest[FeatureNames]

    NumericalCols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    DfTest[NumericalCols] = Scaler.transform(DfTest[NumericalCols])

    # Model Selection (Default AdaBoost
    ModelNames = list(TrainedModels.keys())
    DefaultIndex = ModelNames.index("AdaBoost") if "AdaBoost" in ModelNames else 0
    ModelName = st.selectbox("Select Model", ModelNames, index=DefaultIndex)
    Model = TrainedModels[ModelName]

    # Predict
    Predictions = Model.predict(DfTest)
    PredictionProba = Model.predict_proba(DfTest)[:, 1] if hasattr(Model, "predict_proba") else None

    # Show Results
    DfResult = DfTest.copy()
    DfResult['Churn_Prediction'] = ["Yes" if x==1 else "No" for x in Predictions]
    if PredictionProba is not None:
        DfResult['Churn_Probability'] = PredictionProba.round(2)

    st.write("Prediction Results:")
    st.dataframe(DfResult)


