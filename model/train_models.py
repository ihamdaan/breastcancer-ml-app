import numpy as np
import pandas as pd
import pickle
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

os.makedirs("model", exist_ok=True)

data = load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "kNN":                 KNeighborsClassifier(),
    "Naive Bayes":         GaussianNB(),
    "Random Forest":       RandomForestClassifier(random_state=42),
    "XGBoost":             XGBClassifier(
                                eval_metric='logloss',
                                random_state=42,
                           ),
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "AUC":       roc_auc_score(y_test, y_prob),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1":        f1_score(y_test, y_pred),
        "MCC":       matthews_corrcoef(y_test, y_pred),
    }
    print(f"{name}: Acc={results[name]['Accuracy']:.4f}  AUC={results[name]['AUC']:.4f}  F1={results[name]['F1']:.4f}")

with open("model/saved_models.pkl", "wb") as f:
    pickle.dump((models, scaler, results, data.feature_names), f)

print("\nTraining complete. Models saved to model/saved_models.pkl")