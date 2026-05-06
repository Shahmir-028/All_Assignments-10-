# Simple Linear Regression on Student_Performance.csv
# Predicting Student Scores based on Study Hours

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Load Dataset
df = pd.read_csv("Student_Performance.csv")

# Step 3: Display First 5 Rows
print("First 5 Rows:")
print(df.head())

# Step 4: Check Dataset Info
print("\nDataset Info:")
print(df.info())

# Step 5: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Select Features and Target
# X = Study Hours
# y = Scores

X = df[['Hours Studied']]
y = df['Performance Index']

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train Simple Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 9: Model Coefficients
print("\nIntercept:", model.intercept_)
print("Slope:", model.coef_[0])

# Step 10: Predictions
y_pred = model.predict(X_test)

# Step 11: Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Step 12: Visualization
plt.scatter(X_test, y_test)
plt.plot(X_test, y_pred)
plt.xlabel("Study Hours")
plt.ylabel("Student Scores")
plt.title("Study Hours vs Student Scores")
plt.show()

# Step 13: Predict New Value
new_hours = [[7]]
predicted_score = model.predict(new_hours)

print("\nPredicted Score for 7 Study Hours:", predicted_score[0])
