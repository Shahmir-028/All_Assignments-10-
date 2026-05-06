# Heart Failure Clinical Records - Logistic Regression

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler


# =========================
# STEP 1: Load Dataset
# =========================
df = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())


# =========================
# STEP 2: Check Missing Values
# =========================
print("\nMissing Values:\n", df.isnull().sum())


# =========================
# STEP 3: Features & Target
# =========================
target = "DEATH_EVENT"

X = df.drop(target, axis=1)
y = df[target]


# =========================
# STEP 4: Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# =========================
# STEP 5: Feature Scaling
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================
# STEP 6: Model Training
# =========================
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# =========================
# STEP 7: Predictions
# =========================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# =========================
# STEP 8: Evaluation
# =========================
print("\n===== MODEL PERFORMANCE =====")

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ROC-AUC Score
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))


# =========================
# STEP 9: Sample Prediction
# =========================
sample = [X.iloc[0].values]

sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)

print("\nSample Prediction (0=Safe, 1=Risk):", prediction)
