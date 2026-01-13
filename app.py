from flask import Flask, render_template, request
import numpy as np
import joblib
import os

# Initialize Flask app with explicit static and template folders
app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

# Disable caching for development (helps with CSS updates)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# --------------------------------------------------
# Load trained XGBoost model (NO scaling used)
# --------------------------------------------------
model = joblib.load("final_model.pkl")

# ---------------- HOME ----------------
@app.route("/")
def index():
    return render_template("index.html")

# ---------------- PREDICTION ----------------
@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    result = None

    if request.method == "POST":
        try:
            # -------- FORM INPUTS --------
            age_years = float(request.form["age"])      # Age in YEARS
            height = float(request.form["height"])      # cm
            weight = float(request.form["weight"])      # kg
            ap_hi = float(request.form["ap_hi"])        # systolic
            ap_lo = float(request.form["ap_lo"])        # diastolic

            gender = int(request.form["gender"])        # 1=female, 2=male
            cholesterol = int(request.form["cholesterol"])  # 1,2,3
            gluc = int(request.form["gluc"])            # 1,2,3
            smoke = int(request.form["smoke"])          # 0/1
            alco = int(request.form["alco"])            # 0/1
            active = int(request.form["active"])        # 0/1

            # -------- BMI (same as training) --------
            BMI = weight / ((height / 100) ** 2)

            # -------- FEATURE ORDER MUST MATCH TRAINING --------
            input_data = np.array([[
                age_years,
                height,
                weight,
                ap_hi,
                ap_lo,
                BMI,
                gender,
                cholesterol,
                gluc,
                smoke,
                alco,
                active
            ]])

            # -------- XGBOOST PREDICTION --------
            pred = int(model.predict(input_data)[0])

            # -------- RESULT --------
            if pred == 1:
                result = "⚠️ High Risk of Heart Disease"
            else:
                result = "✅ Low Risk of Heart Disease"

        except Exception as e:
            result = f"Error: {e}"

    return render_template("prediction.html", prediction=result)

# ---------------- ANALYTICS ----------------
@app.route("/analytics")
def analytics():
    return render_template("analytics.html")

# ---------------- ABOUT ----------------
@app.route("/about")
def about():
    return render_template("about.html")

# ---------------- DISCLAIMER ----------------
@app.route("/disclaimer")
def disclaimer():
    return render_template("disclaimer.html")

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    # Check if folders exist
    if not os.path.exists('static/css'):
        print("⚠️ WARNING: static/css folder not found!")
    if not os.path.exists('templates'):
        print("⚠️ WARNING: templates folder not found!")
    
    # Run with debug mode
    app.run(debug=True, host='0.0.0.0', port=10000)