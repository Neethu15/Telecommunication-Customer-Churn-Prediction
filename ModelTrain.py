"""
Telecom Customer Churn Model Training Script (ModelTrain.py)

Description:
- This script loads the cleaned dataset from LoadPreProcess.py script and trains multiple machine learning models,
  performs hyperparameter tuning using GridSearchCV, and evaluates their performance.
- Models included:
    1. Logistic Regression
    2. K-Nearest Neighbors (KNN)
    3. Decision Tree
    4. Random Forest
    5. Support Vector Machine (SVM)
    6. Gradient Boosting
    7. AdaBoost
    8. XGBoost
- Preprocessing steps:
    - Handling missing values
    - Encoding categorical features (one-hot / dummy)
    - Scaling numerical features using StandardScaler
- Hyperparameter tuning is applied for each model to improve accuracy and F1 score.
- Performance metrics displayed include Accuracy, F1 Score, ROC-AUC, Confusion Matrix, and Classification Report.

Returns:
- Trained ML models (joblib file: TrainedModels.joblib)
- Scaler object for numerical features (joblib file: Scaler.joblib)
- List of feature names used for training (joblib file: FeatureNames.joblib)
- Test data and labels for evaluation (joblib files: XTest.joblib, YTest.joblib)
- Console outputs: Best hyperparameters and metrics for all trained models

Requirements:
- Pandas
- Scikit-learn
- XGBoost
- Joblib
"""

#Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from joblib import dump

from LoadPreProcess import LoadData

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
import xgboost as xgb

def TrainAndEvaluate(Df):
    #Load And preprocess
    Df, Scaler = LoadData('Telco_Customer_Churn.csv')

    #Featues And Target
    X = Df.drop('Churn_Yes', axis=1)
    Y = Df['Churn_Yes']

    #Train-Test-Split
    XTrain, XTest, YTrain, YTest = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

    #Defining Models + ParamGrid
    ModelParams = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {"C": [0.1, 1, 10],"solver": ["liblinear", "lbfgs"]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]}),
        "Decision Tree": (DecisionTreeClassifier(), {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]}),
        "Random Forest": (RandomForestClassifier(), {"n_estimators": [100, 200], "max_depth": [5, 10, None]}),
        "SVM": (SVC(probability=True), {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}),
        "Gradient Boosting": (GradientBoostingClassifier(), {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]}),
        "AdaBoost": (AdaBoostClassifier(), {"n_estimators": [50, 100], "learning_rate": [0.5, 1.0]}),
        "XGBoost": (xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss"), {
                   "n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}),
    }

    TrainedModels = {}
    Results = []

    #Grid Search For Each Model
    for Name, (Model,Params) in ModelParams.items():
        print(f"Training {Name} with GridSearchCV ===")

        Grid = GridSearchCV(Model, Params, cv=5, scoring="accuracy", n_jobs=-1, verbose=0)
        Grid.fit(XTrain,YTrain)

        BestModel = Grid.best_estimator_
        TrainedModels[Name] = BestModel

        YPred = BestModel.predict(XTest)
        YProba = BestModel.predict_proba(XTest)[:, 1] if hasattr(BestModel, "predict_proba") else None

        Acc = accuracy_score(YTest, YPred)
        F1 = f1_score(YTest, YPred)
        Roc = roc_auc_score(YTest, YProba) if YProba is not None else None

        Results.append({
            "Model": Name,
            "Best Params": Grid.best_params_,
            "Accuracy": Acc,
            "F1 Score": F1,
            "ROC-AUC": Roc
        })

        print(f"Best Params: {Grid.best_params_}")
        print("Accuracy:", round(Acc, 4))
        print("F1 Score:", round(F1, 4))
        if Roc is not None:
            print("ROC-AUC:", round(Roc, 4))
        print("Confusion Matrix:\n", confusion_matrix(YTest, YPred))
        print("Classification Report:\n", classification_report(YTest, YPred))

        #Show number of iterations/epochs
        if hasattr(BestModel, "n_iter_"):   # LogisticRegression, SVM (sometimes)
            print(f"Epochs (iterations) used: {BestModel.n_iter_}")
        else:
            print("Epochs/iterations: N/A for this model")

    #Create Comparison Table
    ResultsDf = pd.DataFrame(Results) 
    print("\n\nFinal Comparison Table:") 
    print(ResultsDf.sort_values(by="Accuracy", ascending=False))

    #Save Trained Models, Scaler, And Feature names
    dump(TrainedModels, "TrainedModels.joblib")
    dump(Scaler, "Scaler.joblib")
    dump(X.columns.tolist(), "FeatureNames.joblib")
    dump(XTest, "XTest.joblib")
    dump(YTest, "YTest.joblib")

    print("\nAll models, scaler, and features saved successfully!")

    return TrainedModels, Scaler, X.columns, XTest, YTest

# Usage
if __name__ == "__main__":
    TrainedModels, Scaler, FeatureNames, XTest, YTest = TrainAndEvaluate("Telco_Customer_Churn.csv")
