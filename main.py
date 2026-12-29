# =====================================================
# STUDENT PERFORMANCE PREDICTOR
# Day 1 + Day 2 + Day 3 + Day 4
# =====================================================


# -----------------------------------------------------
# 1. IMPORT LIBRARIES
# -----------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# -----------------------------------------------------
# 2. LOAD DATASET
# -----------------------------------------------------

data = pd.read_csv("dataset.csv")

print("\nDATASET INFORMATION")

print("Shape:", data.shape)

print("\nFirst Five Rows:")
print(data.head())


# -----------------------------------------------------
# 3. SELECT SIX FEATURES
# -----------------------------------------------------

selected_features = [
    'Hours_Studied',
    'Attendance',
    'Previous_Scores',
    'Sleep_Hours',
    'Tutoring_Sessions',
    'Physical_Activity'
]

# X contains only our six input features
X = data[selected_features]

# y contains the target variable
y = data['Exam_Score']


print("\nSELECTED FEATURES:")
print(selected_features)

print("\nInput Shape:", X.shape)

print("Target Shape:", y.shape)


# -----------------------------------------------------
# 4. CHECK MISSING VALUES
# -----------------------------------------------------

print("\nMISSING VALUES:")

print(X.isnull().sum())


# -----------------------------------------------------
# 5. SPLIT DATASET
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)

print("\nTRAINING DATA:", X_train.shape)

print("TESTING DATA:", X_test.shape)


# -----------------------------------------------------
# 6. PREPROCESSING PIPELINE
# -----------------------------------------------------

numerical_pipeline = Pipeline([

    ('imputer', SimpleImputer(strategy='median'))

])


# -----------------------------------------------------
# 7. COMPLETE ML PIPELINE
# -----------------------------------------------------

baseline_model = Pipeline([

    ('preprocessor', numerical_pipeline),

    ('regressor', DecisionTreeRegressor(
        random_state=42
    ))

])


# -----------------------------------------------------
# 8. HYPERPARAMETER TUNING
# -----------------------------------------------------

param_grid = {

    'regressor__max_depth': [3, 5, 7, 10, 15],

    'regressor__min_samples_split': [2, 5, 10],

    'regressor__min_samples_leaf': [1, 2, 4],

  'regressor__criterion': [
    'squared_error',
    'absolute_error'
]

}


# -----------------------------------------------------
# 9. GRID SEARCH CV
# -----------------------------------------------------
grid_search = GridSearchCV(

    estimator=baseline_model,

    param_grid=param_grid,

    cv=5,

    scoring='r2',

    n_jobs=1,

    verbose=1

)


print("\nSTARTING HYPERPARAMETER TUNING...")


grid_search.fit(X_train, y_train)


# -----------------------------------------------------
# 10. DISPLAY BEST MODEL INFORMATION
# -----------------------------------------------------

print("\nBEST PARAMETERS:")

print(grid_search.best_params_)


print("\nBEST CROSS VALIDATION SCORE:")

print(grid_search.best_score_)


# Store the best trained pipeline

best_model = grid_search.best_estimator_


# -----------------------------------------------------
# 11. MODEL EVALUATION
# -----------------------------------------------------

# Predict using testing data

y_pred = best_model.predict(X_test)


# Calculate evaluation metrics

r2 = r2_score(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)


print("\nMODEL EVALUATION RESULTS")

print("R2 Score:", r2)

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)


# -----------------------------------------------------
# 12. CHECK OVERFITTING
# -----------------------------------------------------

train_pred = best_model.predict(X_train)

train_r2 = r2_score(y_train, train_pred)

test_r2 = r2_score(y_test, y_pred)


print("\nOVERFITTING CHECK")

print("Training R2:", train_r2)

print("Testing R2:", test_r2)


# -----------------------------------------------------
# 13. FEATURE IMPORTANCE
# -----------------------------------------------------

# Access Decision Tree inside Pipeline

tree_model = best_model.named_steps['regressor']


# Extract feature importance values

importance = tree_model.feature_importances_


# Create DataFrame

importance_df = pd.DataFrame({

    'Feature': selected_features,

    'Importance': importance

})


# Sort by importance

importance_df = importance_df.sort_values(

    by='Importance',

    ascending=False

)


print("\nFEATURE IMPORTANCE")

print(importance_df)


# -----------------------------------------------------
# 14. VISUALIZE FEATURE IMPORTANCE
# -----------------------------------------------------

plt.figure(figsize=(10, 6))


plt.barh(

    importance_df['Feature'],

    importance_df['Importance']

)


plt.ylabel("Importance")

plt.xlabel("Features")

plt.title("Student Performance - Feature Importance")


plt.gca().invert_yaxis()


plt.tight_layout()

plt.show()


# -----------------------------------------------------
# 15. SAVE TRAINED MODEL
# -----------------------------------------------------

joblib.dump(best_model, "student_model.pkl")

joblib.dump(selected_features, "selected_features.pkl")


print("\nMODEL SAVED SUCCESSFULLY!")


# -----------------------------------------------------
# 16. LOAD SAVED MODEL
# -----------------------------------------------------

loaded_model = joblib.load("student_model.pkl")


print("\nSAVED MODEL LOADED SUCCESSFULLY!")


# -----------------------------------------------------
# 17. TEST SAVED MODEL
# -----------------------------------------------------

# Take one student from testing dataset

sample_student = X_test.iloc[[0]]


# Predict using loaded model

prediction = loaded_model.predict(sample_student)


print("\nSAMPLE STUDENT INFORMATION:")

print(sample_student)


print("\nPREDICTED EXAM SCORE:")

print(prediction[0])


print("\nACTUAL EXAM SCORE:")

print(y_test.iloc[0])


# -----------------------------------------------------
# END OF PROJECT CODE
# -----------------------------------------------------



# SAVE TRAINED MODEL
joblib.dump(best_model, "student_model.pkl")

# SAVE SELECTED FEATURES
joblib.dump(selected_features, "selected_features.pkl")

print("Model and features saved successfully!")