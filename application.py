import os
import pickle
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__, static_folder="css")
car = pd.read_csv("cleaned_car_quikr.csv")
with open("LinearRegressionModel.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/", methods=["GET", "POST"])
def index():
    companies = sorted(car["company"].unique())
    years = sorted(car["year"].unique(), reverse=True)
    fuel_types = sorted(car["fuel_type"].unique())

    models_by_company = {
        comp: sorted(car.loc[car["company"] == comp, "name"].unique())
        for comp in companies
    }

    prediction = None
    error = None
    selected = {}

    if request.method == "POST":
        company = request.form.get("company", "").strip()
        car_model = request.form.get("car_model", "").strip()
        fuel = request.form.get("fuel_type", "").strip()

        try:
            car_year = int(request.form.get("year", ""))
            kms_driven = int(request.form.get("kilo_driven", ""))
            if kms_driven < 0:
                raise ValueError("Kilometers must be non-negative.")

            input_df = pd.DataFrame(
                [[car_model, company, car_year, kms_driven, fuel]],
                columns=["name", "company", "year", "kms_driven", "fuel_type"],
            )
            prediction = max(0.0, round(float(model.predict(input_df)[0]), 2))
            selected = {
                "company": company,
                "car_model": car_model,
                "year": car_year,
                "fuel_type": fuel,
                "kilo_driven": kms_driven,
            }
        except (ValueError, TypeError):
            error = "Please enter valid values for all fields."

    return render_template(
        "index.html",
        companies=companies,
        year=years,
        fuel_type=fuel_types,
        models_by_company=models_by_company,
        prediction=prediction,
        error=error,
        selected=selected,
    )


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")