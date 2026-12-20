from pathlib import Path
from flask import Flask, render_template, request
import pandas as pd
import pickle

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "css"),
    static_url_path="/css",
)
car = pd.read_csv(BASE_DIR / "cleaned_car_quikr.csv")
with open(BASE_DIR / "LinearRegressionModel.pkl", "rb") as f:
    model = pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def index():
    companies   = sorted(car['company'].unique())
    car_models  = sorted(car['name'].unique())
    year        = sorted(car['year'].unique(), reverse=True)
    fuel_type   = sorted(car['fuel_type'].unique())

    models_by_company = {
        comp: sorted(car.loc[car['company'] == comp, 'name'].unique())
        for comp in companies
    }

    prediction = None
    selected = {}

    if request.method == 'POST':
        company    = request.form.get('company')
        car_model  = request.form.get('car_model')
        car_year   = int(request.form.get('year'))
        fuel       = request.form.get('fuel_type')
        kms_driven = int(request.form.get('kilo_driven'))

        input_df = pd.DataFrame(
            [[car_model, company, car_year, kms_driven, fuel]],
            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
        )
        prediction = round(float(model.predict(input_df)[0]), 2)
        selected = {
            'company': company,
            'car_model': car_model,
            'year': car_year,
            'fuel_type': fuel,
            'kilo_driven': kms_driven,
        }

    return render_template(
        "index.html",
        companies=companies,
        car_models=car_models,
        year=year,
        fuel_type=fuel_type,
        models_by_company=models_by_company,
        prediction=prediction,
        selected=selected,
    )

    

if __name__ == "__main__":
    app.run(debug=True)