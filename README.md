# Quikr Car Price Predictor

End-to-end machine learning web app that predicts used-car resale prices from Quikr listings using **scikit-learn** and **Flask**.

- **Live Demo:** https://quickr-car-price-predictor.onrender.com/

![App Screenshot](assets/image.png)

## Dataset & Cleaning
- Raw dataset: `quikr_car.csv` (**892 rows**)
- Cleaned dataset: `cleaned_car_quikr.csv` (**815 rows**)
- Cleaning steps: removed non-numeric `year` values, dropped `"Ask For Price"` rows, stripped commas/`kms` suffixes from `Price` and `kms_driven`, dropped missing `fuel_type`, trimmed `name` to the first 3 words, and removed extreme price outliers.

## Model Comparison (5-Fold Cross-Validation)
| Model | CV R² (mean ± std) | CV MAE (₹) |
|---|---|---|
| LinearRegression | 0.105 | 129298.966 |
| Ridge (alpha=1.0) | 0.015 | 217539.626 |
| Log-Ridge (alpha=1.0) | 0.050 | 197899.205 |
| RandomForest | 0.105 | 106942.406 |

![Price Distribution](assets/price_distribution.png)
![Actual vs Predicted](assets/actual_vs_predicted.png)

## Tech Stack
- **ML:** Python, pandas, NumPy, scikit-learn, Matplotlib
- **Web:** Flask, Jinja2, Bootstrap 4, Gunicorn

## Run Locally
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
python application.py
```
Then open `http://127.0.0.1:5000`.

## Limitations & Future Improvements
- Small dataset (815 listings) limits generalization to rare car models.
- Missing key pricing features such as city, owner count, transmission, and car condition.
- Next steps: train on a larger multi-city dataset and add prediction intervals.