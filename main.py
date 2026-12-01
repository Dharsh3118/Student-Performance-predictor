
# 1. Import libraries

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 2. Load dataset

data = pd.read_csv("dataset.csv")

print("===== STUDENT PERFORMANCE DATASET =====")
print(data.head())


# 3. Separate features and target

X = data[['Study_Hours', 'Attendance', 'Previous_Marks']]

y = data['Result']


# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 5. Create and train model

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# 6. Evaluate model

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== MODEL EVALUATION =====")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# 7. Get input from user

print("\n===== STUDENT PERFORMANCE PREDICTION =====")

study_hours = float(input("Enter Study Hours: "))

attendance = float(input("Enter Attendance Percentage: "))

previous_marks = float(input("Enter Previous Marks: "))


# 8. Prepare user input

new_student = pd.DataFrame(
    [[study_hours, attendance, previous_marks]],
    columns=['Study_Hours', 'Attendance', 'Previous_Marks']
)


# 9. Predict student result

result = model.predict(new_student)


# 10. Display prediction

print("\n===== PREDICTION RESULT =====")

print("Study Hours:", study_hours)
print("Attendance:", attendance, "%")
print("Previous Marks:", previous_marks)

print("Predicted Student Result:", result[0])
