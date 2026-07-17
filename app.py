from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
model = joblib.load("loan_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "age": [int(request.form["age"])],
        "gender": [request.form["gender"]],
        "marital_status": [request.form["marital_status"]],
        "annual_income": [int(request.form["annual_income"])],
        "loan_amount": [int(request.form["loan_amount"])],
        "credit_score": [int(request.form["credit_score"])],
        "num_dependents": [int(request.form["num_dependents"])],
        "existing_loans_count": [int(request.form["existing_loans_count"])],
        "employment_status": [request.form["employment_status"]],
    }

    df = pd.DataFrame(data)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0].max() * 100

    result = "✅ Loan Approved" if prediction == 1 else "❌ Loan Rejected"

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability, 2),
        approved=(prediction == 1)
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
