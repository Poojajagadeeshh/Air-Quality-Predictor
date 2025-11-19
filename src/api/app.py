from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '../../models/aqi_rf_model.pkl')
model = joblib.load(MODEL_PATH)

DASHBOARD_PATH = os.path.join(os.path.dirname(__file__), '../dashboard')

@app.route('/')
def home():
    return send_from_directory(DASHBOARD_PATH, 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = np.array([[ data['pm10'], data['o3'], data['no2'], data['so2'],
                           data['co'], data['temperature_c'], data['humidity_percent'] ]])

    prediction = model.predict(features)
    return jsonify({'predicted_pm25': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)

