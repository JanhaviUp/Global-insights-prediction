import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# Load dataset
df = pd.read_csv(r"D:\Downloads\unemployment\cleaned_world_data.csv")

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# Identify and print non-numeric columns
non_numeric_cols = df.select_dtypes(exclude=["number"]).columns
print("⚠️ Non-Numeric Columns:", non_numeric_cols.tolist())

# Remove non-numeric columns (like country names)
df = df.select_dtypes(include=["number"])

# Convert percentage columns to numeric (ignore non-numeric columns)
for col in df.columns:
    if df[col].dtype == "object":  # Only process string-based columns
        df[col] = pd.to_numeric(df[col].str.replace("%", "", regex=True), errors="coerce")

# Define target columns
unemployment_target = "unemployment rate"
gdp_target = "gdp"

# Ensure no missing values in target variables
y_unemployment = df[unemployment_target].fillna(df[unemployment_target].median())
y_gdp = df[gdp_target].fillna(df[gdp_target].median())

# Define feature columns (must be numeric)
features = [
    "population: labor force participation (%)", "tax revenue (%)", "cpi change (%)", 
    "forested area (%)", "calling code", "co2-emissions", "birth rate", 
    "life expectancy", "population"
]

# Keep only numeric columns
features = [col for col in features if col in df.columns]

# Convert all feature columns to numeric
X = df[features].apply(pd.to_numeric, errors="coerce").fillna(df[features].median())

# Train Unemployment Model
X_train_u, X_test_u, y_train_u, y_test_u = train_test_split(X, y_unemployment, test_size=0.2, random_state=42)
model_unemployment = XGBRegressor(n_estimators=100, random_state=42)
model_unemployment.fit(X_train_u, y_train_u)
pickle.dump(model_unemployment, open(r"D:\Downloads\unemployment\model_unemployment.pkl", "wb"))

# Train GDP Model
X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(X, y_gdp, test_size=0.2, random_state=42)
model_gdp = XGBRegressor(n_estimators=100, random_state=42)
model_gdp.fit(X_train_g, y_train_g)
pickle.dump(model_gdp, open(r"D:\Downloads\unemployment\model_gdp.pkl", "wb"))

print("✅ Models trained and saved successfully!")
