# Ice Cream Selling - Logistic Regression (Binary Classification)

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


# =========================
# STEP 1: Load Dataset
# =========================
df = pd.read_csv("Ice_cream selling data.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())


# =========================
# STEP 2: Features & Target
# =========================
# IMPORTANT: Column name 'Sell' ko apne dataset ke hisaab se adjust karein
target_column = "Sell"

X = df.drop(target_column, axis=1)
y = df[target_column]


# =========================
# STEP 3: Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# STEP 4: Feature Scaling
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================
# STEP 5: Model Training
# =========================
model = LogisticRegression()

model.fit(X_train, y_train)


# =========================
# STEP 6: Predictions
# =========================
y_pred = model.predict(X_test)


# =========================
# STEP 7: Evaluation
# =========================
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nModel Evaluation:")
print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)


# =========================
# STEP 8: New Prediction
# =========================
# Example input (values apne dataset ke according change karein)
# Example: temperature, price, etc.
new_data = [X.iloc[0].values]  # sample input from dataset

new_data_scaled = scaler.transform(new_data)

prediction = model.predict(new_data_scaled)

print("\nSample Prediction (for first row):", prediction)


# =========================
# END
# =========================
