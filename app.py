from flask import Flask, request, jsonify
import pandas as pd
import os
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

DATA_FILE = "temperature_data.csv"

# -------- CREATE CSV IF NOT EXISTS --------
if not os.path.exists(DATA_FILE):
    df = pd.DataFrame(columns=["time", "inside_temp", "outside_temp"])
    df.to_csv(DATA_FILE, index=False)

# -------- CLEAN DATA --------
def clean_data(data):
    data = data[pd.to_numeric(data['inside_temp'], errors='coerce').notnull()]
    data['inside_temp'] = pd.to_numeric(data['inside_temp'], errors='coerce')
    data['outside_temp'] = pd.to_numeric(data['outside_temp'], errors='coerce')
    data['time'] = pd.to_numeric(data['time'], errors='coerce')
    return data.dropna()

# -------- LIMIT DATA --------
def limit_data(data, max_rows=5000):
    if len(data) > max_rows:
        data = data.iloc[-max_rows:]
    return data

# -------- TRAIN MODEL --------
def train_model(data):
    temp_data = data.copy()

    temp_data['next_inside_temp'] = temp_data['inside_temp'].shift(-1)

    train_data = temp_data.dropna()

    features = []
    targets = []

    window_size = 12 if len(train_data) >= 12 else 1

    for i in range(len(train_data) - window_size):
        temp_window = train_data['inside_temp'].iloc[i:i+window_size].values.tolist()
        outside = train_data['outside_temp'].iloc[i+window_size]

        features.append(temp_window + [outside])
        targets.append(train_data['inside_temp'].iloc[i+window_size])

    X = pd.DataFrame(features)
    y = pd.Series(targets)

    model = RandomForestRegressor()
    model.fit(X, y)

    return model, window_size

# -------- PREDICT --------
def predict_next(model, data, window_size):
    if window_size == 1:
        latest_inside = [data['inside_temp'].iloc[-1]]
    else:
        latest_inside = data['inside_temp'].iloc[-window_size:].values.tolist()

    latest_outside = data['outside_temp'].iloc[-1]

    input_data = latest_inside + [latest_outside]

    prediction = model.predict([input_data])[0]

    return prediction

# -------- CONTROL --------
def control_logic(prediction):
    if prediction > 8:
        return "COOLING_ON"
    elif prediction < 2:
        return "COOLING_OFF"
    else:
        return "STABLE"

# -------- HOME ROUTE --------
@app.route('/')
def home():
    return "Vaccine Cold Storage ML API Running"

# -------- PREDICT ROUTE --------
@app.route('/predict', methods=['POST'])
def predict():

    req_data = request.json

    inside_temp = float(req_data['inside_temp'])
    outside_temp = float(req_data['outside_temp'])

    # load existing data
    # load existing data safely
    try:
        data = pd.read_csv(DATA_FILE)
    except:
        data = pd.DataFrame(columns=["time", "inside_temp", "outside_temp"])

    data = clean_data(data)
    data = limit_data(data)

    # get next time
    if len(data) == 0:
        next_time = 1
    else:
        next_time = int(data['time'].iloc[-1]) + 1

    # add new sensor reading
    new_row = pd.DataFrame({
        "time": [next_time],
        "inside_temp": [inside_temp],
        "outside_temp": [outside_temp]
    })

    data = pd.concat([data, new_row], ignore_index=True)

    # train model if enough data
    if len(data) >= 5:

        model, window_size = train_model(data)

        prediction = predict_next(model, data, window_size)

        action = control_logic(prediction)

    else:
        prediction = inside_temp
        action = "WAITING_FOR_DATA"

    # save updated data
    data = data[['time', 'inside_temp', 'outside_temp']]
    data.to_csv(DATA_FILE, index=False)

    # return result to ESP32
    return jsonify({
        "predicted_temp": round(float(prediction), 2),
        "control_action": action
    })

# -------- RUN APP --------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)