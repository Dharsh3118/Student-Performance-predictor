
# =====================================================
# STUDENT PERFORMANCE PREDICTOR
# FLASK BACKEND
# =====================================================


# -----------------------------------------------------
# 1. IMPORT LIBRARIES
# -----------------------------------------------------

from flask import Flask, render_template, request
import pandas as pd
import joblib


# -----------------------------------------------------
# 2. CREATE FLASK APPLICATION
# -----------------------------------------------------

app = Flask(__name__)


# -----------------------------------------------------
# 3. LOAD TRAINED ML MODEL AND FEATURES
# -----------------------------------------------------

model = joblib.load("student_model.pkl")

selected_features = joblib.load("selected_features.pkl")


# -----------------------------------------------------
# 4. HOME PAGE ROUTE
# -----------------------------------------------------

@app.route('/')
def home():

    # Display the HTML webpage
    return render_template('index.html')


# -----------------------------------------------------
# 5. PREDICTION ROUTE
# -----------------------------------------------------

@app.route('/predict', methods=['POST'])
def predict():

    # ---------------------------------------------
    # A. GET INPUT VALUES FROM HTML FORM
    # ---------------------------------------------

    hours = float(request.form['Hours_Studied'])

    attendance = float(request.form['Attendance'])

    previous = float(request.form['Previous_Scores'])

    sleep = float(request.form['Sleep_Hours'])

    tutoring = float(request.form['Tutoring_Sessions'])

    activity = float(request.form['Physical_Activity'])


    # ---------------------------------------------
    # B. CREATE DATAFRAME
    # ---------------------------------------------

    input_data = pd.DataFrame([{

        'Hours_Studied': hours,

        'Attendance': attendance,

        'Previous_Scores': previous,

        'Sleep_Hours': sleep,

        'Tutoring_Sessions': tutoring,

        'Physical_Activity': activity

    }])


    # ---------------------------------------------
    # C. MAKE PREDICTION
    # ---------------------------------------------

    prediction = model.predict(input_data)

    predicted_score = round(float(prediction[0]), 2)


    # ---------------------------------------------
    # D. SEND RESULT TO HTML PAGE
    # ---------------------------------------------

    return render_template(

        'index.html',

        prediction=predicted_score

    )


# -----------------------------------------------------
# 6. RUN FLASK APPLICATION
# -----------------------------------------------------

if __name__ == '__main__':

    app.run(debug=True)
