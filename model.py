import pandas as pd
import time
import random
from sklearn.ensemble import RandomForestRegressor
import os

DATA_FILE = "temperature_data.csv"
PRED_FILE = "predictions.csv"

# -------- CREATE FILE IF NOT EXISTS --------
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

    # create target (ONLY for training, not saved)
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

# -------- MAIN LOOP --------
while True:
    try:
        data = pd.read_csv(DATA_FILE)
    except:
        data = pd.DataFrame(columns=["time", "inside_temp", "outside_temp"])

    data = clean_data(data)
    data = limit_data(data)

    if len(data) < 5:
        print("Waiting for more data...")
        time.sleep(10)
        continue

    # -------- LAST VALUES --------
    last_inside = data['inside_temp'].iloc[-1]
    last_outside = data['outside_temp'].iloc[-1]
    last_time = int(data['time'].iloc[-1])

    # -------- TRAIN --------
    model, window_size = train_model(data)

    # -------- PREDICT --------
    prediction = predict_next(model, data, window_size)
    print(f"Predicted Temp: {prediction:.2f} °C")

    # -------- CREATE NEW ROW --------
    new_time = last_time + 1
    new_inside = prediction  # feedback
    new_outside = last_outside + random.uniform(-0.5, 0.5)

    new_row = pd.DataFrame({
        "time": [new_time],
        "inside_temp": [new_inside],
        "outside_temp": [new_outside]
    })

    data = pd.concat([data, new_row], ignore_index=True)

    # -------- SAVE CLEAN CSV --------
    data = data[['time', 'inside_temp', 'outside_temp']]
    data.to_csv(DATA_FILE, index=False)

    # -------- SAVE PREDICTION --------
    pred_row = pd.DataFrame({
        "time": [new_time],
        "predicted_temp": [prediction]
    })

    pred_row.to_csv(PRED_FILE, mode='a', index=False,
                    header=not os.path.exists(PRED_FILE))

    # -------- DEBUG --------
    

    # -------- CONTROL --------
    action = control_logic(prediction)
    print("Control Action:", action)

    print("---- cycle complete ----\n")

    time.sleep(10)