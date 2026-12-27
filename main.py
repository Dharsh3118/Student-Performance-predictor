
# ============================================================
# STUDENT PERFORMANCE PREDICTOR
# Machine Learning Project using Decision Tree Regression
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeRegressor

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

# Read the CSV file using Pandas

data = pd.read_csv("dataset.csv")

print("\n===== DATASET INFORMATION =====")

# Display the first five records

print(data.head())

# Display the number of rows and columns

print("\nDataset Shape:", data.shape)

# Display column names

print("\nDataset Columns:")
print(data.columns)


# ------------------------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------

# X contains all input features (student information)

X = data.drop("Exam_Score", axis=1)

# y contains the target we want to predict

y = data["Exam_Score"]

print("\n===== FEATURES AND TARGET =====")

print("X Shape:", X.shape)
print("y Shape:", y.shape)


# ------------------------------------------------------------
# 4. IDENTIFY DIFFERENT TYPES OF FEATURES
# ------------------------------------------------------------

# Numerical columns
# These columns contain numerical values.

numerical_columns = [
    'Hours_Studied',
    'Attendance',
    'Sleep_Hours',
    'Previous_Scores',
    'Tutoring_Sessions',
    'Physical_Activity'
]


# Ordinal categorical columns
# These categories have a meaningful order.

ordinal_columns = [
    'Parental_Involvement',
    'Access_to_Resources',
    'Motivation_Level',
    'Family_Income',
    'Teacher_Quality',
    'Parental_Education_Level',
    'Distance_from_Home'
]


# Nominal categorical columns
# These categories do not have a meaningful order.

nominal_columns = [
    'Extracurricular_Activities',
    'Internet_Access',
    'School_Type',
    'Peer_Influence',
    'Learning_Disabilities',
    'Gender'
]


# ------------------------------------------------------------
# 5. SPLIT THE DATASET INTO TRAINING AND TESTING DATA
# ------------------------------------------------------------

# 80% of data is used for training.
# 20% of data is used for testing.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n===== DATASET SPLITTING =====")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# ------------------------------------------------------------
# 6. NUMERICAL PREPROCESSING PIPELINE
# ------------------------------------------------------------

# Missing numerical values are replaced with the median.

numerical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])


# ------------------------------------------------------------
# 7. ORDINAL CATEGORICAL PREPROCESSING PIPELINE
# ------------------------------------------------------------

# First, missing values are filled using the most frequent value.
# Then, categories are converted into ordered numerical values.

ordinal_pipeline = Pipeline(steps=[

    ('imputer', SimpleImputer(strategy='most_frequent')),

    ('encoder', OrdinalEncoder(
        categories=[

            ['Low', 'Medium', 'High'],

            ['Low', 'Medium', 'High'],

            ['Low', 'Medium', 'High'],

            ['Low', 'Medium', 'High'],

            ['Low', 'Medium', 'High'],

            ['High School', 'College', 'Postgraduate'],

            ['Near', 'Moderate', 'Far']

        ],
        handle_unknown='use_encoded_value',
        unknown_value=-1
    ))

])


# ------------------------------------------------------------
# 8. NOMINAL CATEGORICAL PREPROCESSING PIPELINE
# ------------------------------------------------------------

# First, missing values are filled using the most frequent value.
# Then, One-Hot Encoding converts categories into binary columns.

nominal_pipeline = Pipeline(steps=[

    ('imputer', SimpleImputer(strategy='most_frequent')),

    ('encoder', OneHotEncoder(handle_unknown='ignore'))

])


# ------------------------------------------------------------
# 9. COMBINE ALL PREPROCESSING PIPELINES
# ------------------------------------------------------------

# ColumnTransformer applies the correct preprocessing
# pipeline to the corresponding columns.

preprocessor = ColumnTransformer(transformers=[

    ('num', numerical_pipeline, numerical_columns),

    ('ord', ordinal_pipeline, ordinal_columns),

    ('nom', nominal_pipeline, nominal_columns)

])


# ------------------------------------------------------------
# 10. CREATE THE COMPLETE MACHINE LEARNING PIPELINE
# ------------------------------------------------------------

# This pipeline connects preprocessing and model training.

model_pipeline = Pipeline(steps=[

    ('preprocessing', preprocessor),

    ('regressor', DecisionTreeRegressor(max_depth=15,random_state=42))

])


# ------------------------------------------------------------
# 11. TRAIN THE MODEL
# ------------------------------------------------------------

# fit() learns preprocessing rules from training data
# and trains the Decision Tree model.

model_pipeline.fit(X_train, y_train)

print("\n===== MODEL TRAINING =====")

print("Model training completed successfully!")


# ------------------------------------------------------------
# 12. MAKE PREDICTIONS
# ------------------------------------------------------------

# The trained model predicts exam scores
# using previously unseen testing data.

y_pred = model_pipeline.predict(X_test)

print("\n===== PREDICTIONS =====")

print(y_pred[:10])


# ------------------------------------------------------------
# 13. COMPARE ACTUAL AND PREDICTED SCORES
# ------------------------------------------------------------

comparison = pd.DataFrame({

    'Actual Score': y_test.values[:10],

    'Predicted Score': y_pred[:10]

})

print("\n===== ACTUAL VS PREDICTED =====")

print(comparison)


# ------------------------------------------------------------
# 14. EVALUATE THE MODEL
# ------------------------------------------------------------

# MAE: Average absolute prediction error.

mae = mean_absolute_error(y_test, y_pred)


# MSE: Average squared prediction error.

mse = mean_squared_error(y_test, y_pred)


# RMSE: Square root of MSE.

rmse = mse ** 0.5


# R2: Measures how well the model explains
# variations in exam scores.

r2 = r2_score(y_test, y_pred)


print("\n===== MODEL EVALUATION =====")

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)

print("R2 Score:", r2)


# ------------------------------------------------------------
# 15. CHECK FOR OVERFITTING
# ------------------------------------------------------------

# Generate predictions using training data.

train_predictions = model_pipeline.predict(X_train)


# Calculate training and testing R2 scores.

train_r2 = r2_score(y_train, train_predictions)

test_r2 = r2_score(y_test, y_pred)


print("\n===== OVERFITTING CHECK =====")

print("Training R2:", train_r2)

print("Testing R2:", test_r2)


# ------------------------------------------------------------
# END OF DAY 2 BASELINE MODEL
# ------------------------------------------------------------

print("\n===== PROJECT EXECUTION COMPLETED =====")
