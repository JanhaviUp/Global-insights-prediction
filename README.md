# Global Insights Prediction

A Flask web application that uses machine-learning models to predict GDP and unemployment rates from economic and demographic indicators.

## Features

- Select a country and view its available data.
- Predict GDP or unemployment using trained machine-learning models.
- Use indicators such as labor-force participation, tax revenue, population, and life expectancy.

## Tech stack

- Python
- Flask
- pandas
- joblib
- scikit-learn
- XGBoost

## Project structure

```text
Global-insights-prediction/
├── Templates/
│   └── index.html
├── app.py
├── cleaned_world_data.csv
├── model_gdp.pkl
├── model_unemployment.pkl
├── train_model.py
└── ...
```

## Setup and run

1. Clone the repository:

   ```bash
   git clone https://github.com/JanhaviUp/Global-insights-prediction.git
   cd Global-insights-prediction
   ```

2. Install the required packages:

   ```bash
   pip install flask pandas joblib scikit-learn xgboost
   ```

3. Start the application from the project directory:

   ```bash
   python app.py
   ```

4. Open this address in your browser:

   ```text
   http://127.0.0.1:5000
   ```

## Data and models

The application reads country data from `cleaned_world_data.csv` and loads the trained models from `model_gdp.pkl` and `model_unemployment.pkl`. Keep these files in the project directory when running the app.

## Notes

- `train_model.py` currently contains local file paths. Update them before running the training script on another computer.
- The template folder is named `Templates`. On case-sensitive systems, Flask may expect it to be named `templates`.
- The app is configured for local development; review its settings before deploying it publicly.
