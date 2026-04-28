from flask import Flask, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Dummy model (replace with your logic later)
def train_model():
    X = [[5.2, 5.3, 5.4, 32], [5.3, 5.4, 5.5, 33]]
    y = [5.5, 5.7]
    model = RandomForestRegressor()
    model.fit(X, y)
    return model

model = train_model()

@app.route('/')
def home():
    return "ML API Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    inside = data["inside"]
    outside = data["outside"]

    prediction = model.predict([inside + [outside]])[0]

    return jsonify({"predicted_temp": float(prediction)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)