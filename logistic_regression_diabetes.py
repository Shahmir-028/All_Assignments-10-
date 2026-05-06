# Logistic Regression on Pima Indians Diabetes Dataset
# Binary Classification (0 = No Diabetes, 1 = Diabetes)

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load Dataset
df = pd.read_csv("diabetes2-dataset.csv")

# Step 3: Display First 5 Rows
print("First 5 Rows:")
print(df.head())

# Step 4: Dataset Info
print("\nDataset Info:")
print(df.info())

# Step 5: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Select Features and Target
# X = Input Features
# y = Outcome (0 or 1)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 9: Predictions
y_pred = model.predict(X_test)

# Step 10: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Step 11: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Step 12: Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 13: Predict New Patient Example

new_patient = [[5, 120, 72, 35, 0, 32.5, 0.5, 28]]
prediction = model.predict(new_patient)

if prediction[0] == 1:
    print("\nPrediction: Diabetic")
else:
    print("\nPrediction: Not Diabetic")
