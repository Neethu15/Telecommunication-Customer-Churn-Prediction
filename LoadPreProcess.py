"""
Telecom Customer Churn Data Loading and Preprocessing Script (LoadPreProcess.py)

Description:
- This script loads the telecom customer churn dataset from a CSV file.
- Performs preprocessing steps to clean and prepare the data for machine learning models:
    1. Handles missing values:
        - Numeric features: fill with median
        - Categorical features: fill with mode
    2. Encodes categorical features into numerical form (0/1) using one-hot encoding.
    3. Scales numerical features ('tenure', 'MonthlyCharges', 'TotalCharges') using StandardScaler.
    4. Ensures feature names are consistent with PascalCase.

Functions:
- `LoadData(Path)`: 
    - Input: Path to the dataset CSV file
    - Output: Preprocessed Pandas DataFrame ready for ML training/testing

Returns:
- Cleaned and preprocessed DataFrame
- Scaled numerical features
- Encoded categorical features

Requirements:
- Pandas
- NumPy
- Scikit-learn
"""

#Importing Libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def LoadData(Path):
    #Loading Dataset
    Df = pd.read_csv('Telco_Customer_Churn.csv')

    #Exploring The Dataset
    print(Df.head())
    print(Df.info())
    print(Df.isnull().sum())

    #Dropping 'customerID' - Irrelevant
    if 'customerID' in Df.columns:
        Df = Df.drop('customerID', axis=1)

    #Handling Missing Values
    #Filling Categorical Columns With Mode & Numerical Ones With Median
    for Col in Df.columns:
        if Df[Col].dtype == 'object':
            Df[Col] = Df[Col].fillna(Df[Col].mode()[0])
        else:
            Df[Col] = Df[Col].fillna(Df[Col].median()) 

    # Convert TotalCharges to numeric.
    if 'TotalCharges' in Df.columns:
        Df['TotalCharges'] = pd.to_numeric(Df['TotalCharges'], errors='coerce')
        Df['TotalCharges'] = Df['TotalCharges'].fillna(Df['TotalCharges'].median())

    # One-hot encode categorical columns
    Df = pd.get_dummies(Df, drop_first=True, dtype=int)

    # Scale only numerical columns
    NumericalCols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    Scaler = StandardScaler()
    Df[NumericalCols] = Scaler.fit_transform(Df[NumericalCols])

    return Df, Scaler
