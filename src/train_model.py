import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import os

# Load processed dataset
df = pd.read_csv('../data/processed/clean_aqi.csv')

# Target variable: PM2.5 (Air Quality prediction)
y = df['pm25']
X = df.drop('pm25', axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model Accuracy (R2 Score): {r2:.2f}")
print(f"Mean Absolute Error: {mae:.2f}")

# Save model
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/aqi_rf_model.pkl')

print("Model saved successfully as '../models/aqi_rf_model.pkl'")
