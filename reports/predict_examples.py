# Uses the saved model to predict some example trips at different times.
# Run from the project folder:  python reports/predict_examples.py
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

sys.path.append('.')
from src.features import build_features

model = joblib.load('models/best_model.joblib')

places = {
    'Times Square': (40.7580, -73.9855),
    'JFK Airport': (40.6413, -73.7781),
    'Grand Central': (40.7527, -73.9772),
    'Wall Street': (40.7060, -74.0086),
}
trips = [('Times Square', 'JFK Airport'), ('Times Square', 'Grand Central'), ('Times Square', 'Wall Street')]
times = {'Tue 5:30 PM (rush hour)': datetime(2016, 3, 15, 17, 30),
         'Sun 6:00 AM (empty)': datetime(2016, 3, 13, 6, 0)}

rows = []
for start, end in trips:
    row = {'trip': f'{start} -> {end}'}
    for label, when in times.items():
        trip = pd.DataFrame([{
            'tpep_pickup_datetime': when,
            'pickup_latitude': places[start][0], 'pickup_longitude': places[start][1],
            'dropoff_latitude': places[end][0], 'dropoff_longitude': places[end][1],
            'passenger_count': 1, 'VendorID': 2, 'RatecodeID': 1.0, 'store_and_fwd_flag': 'N',
        }])
        minutes = np.clip(np.expm1(model.predict(build_features(trip))), 1, 180)[0]
        row[label] = round(float(minutes), 1)
    rows.append(row)

print(pd.DataFrame(rows).to_string(index=False))
