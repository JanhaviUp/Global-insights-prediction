from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load dataset and models
data = pd.read_csv("cleaned_world_data.csv")
data = data.drop_duplicates(subset="Country")
model_gdp = joblib.load("model_gdp.pkl")
model_unemployment = joblib.load("model_unemployment.pkl")

@app.route('/')
def index():
    countries = data["Country"].tolist()
    return render_template("index.html", countries=countries)

@app.route('/get_data/<country>')
def get_data(country):
    row = data[data["Country"] == country]
    if row.empty:
        return jsonify({})
    return jsonify(row.iloc[0].to_dict())

@app.route('/predict', methods=['POST'])
def predict():
    model_type = request.form.get("model_type")
    features = extract_features(request.form)
    if model_type == "gdp":
        prediction = model_gdp.predict([features])[0]
        result = f"Predicted GDP: {prediction:.2f}"
    else:
        prediction = model_unemployment.predict([features])[0]
        result = f"Predicted Unemployment Rate: {prediction:.2f}"
    
    return render_template("index.html", countries=data["Country"].tolist(), prediction_text=result)

@app.route('/get_predictions/<country>')
def get_predictions(country):
    row = data[data["Country"] == country]
    if row.empty:
        return jsonify({"error": "Country not found"})
    features = extract_features(row.iloc[0])
    gdp = model_gdp.predict([features])[0]
    unemployment = model_unemployment.predict([features])[0]
    return jsonify({
        "country": country,
        "gdp": round(gdp, 2),
        "unemployment": round(unemployment, 2)
    })

def extract_features(source):
    return [
        float(source["Population: Labor force participation (%)"]),
        float(source["Tax revenue (%)"]),
        float(source["CPI Change (%)"]),
        float(source["Forested Area (%)"]),
        float(source["Calling Code"]),
        float(source["Co2-Emissions"]),
        float(source["Birth Rate"]),
        float(source["Life expectancy"]),
        float(source["Population"]),
    ]

if __name__ == '__main__':
    app.run(debug=True)
