"""
Simple GUI for the trip duration model (bonus requirement).

Run from the project folder:
    streamlit run app/app.py
"""

import json
import sys
from datetime import date, datetime, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.features import build_features, haversine_km  # noqa: E402

# a few well-known places so the user doesn't have to type coordinates
PLACES = {
    "Times Square": (40.7580, -73.9855),
    "Central Park (South)": (40.7644, -73.9730),
    "Wall Street": (40.7060, -74.0086),
    "Grand Central Terminal": (40.7527, -73.9772),
    "Empire State Building": (40.7484, -73.9857),
    "Brooklyn (Downtown)": (40.6928, -73.9903),
    "Upper East Side": (40.7736, -73.9566),
    "Harlem": (40.8116, -73.9465),
    "Penn Station": (40.7506, -73.9935),
    "Brooklyn Bridge": (40.7061, -73.9969),
    "Columbia University": (40.8075, -73.9626),
    "Yankee Stadium": (40.8296, -73.9262),
    "Williamsburg": (40.7081, -73.9571),
    "JFK Airport": (40.6413, -73.7781),
    "LaGuardia Airport": (40.7769, -73.8740),
    "Penn Station": (40.7506, -73.9935),
    "Brooklyn Bridge": (40.7061, -73.9969),
    "Columbia University": (40.8075, -73.9626),
    "Yankee Stadium": (40.8296, -73.9262),
    "Williamsburg": (40.7081, -73.9571),
}


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    return model, info


def place_input(label, default):
    """Pick a known place, or type coordinates by hand."""
    choice = st.selectbox(label, list(PLACES) + ["Custom coordinates"], index=list(PLACES).index(default))
    if choice == "Custom coordinates":
        lat = st.number_input(f"{label} latitude", 40.50, 40.95, 40.75, format="%.5f")
        lon = st.number_input(f"{label} longitude", -74.30, -73.65, -73.98, format="%.5f")
        return lat, lon
    return PLACES[choice]


st.set_page_config(page_title="NYC Taxi Trip Duration", page_icon="🚕")
st.title("🚕 NYC Taxi Trip Duration Predictor")
st.write("Choose where the trip starts and ends and when, and the model estimates how long it will take.")

model, info = load_model()
with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {info['model_name']}")
    st.write(f"**Test RMSE:** {info['test_RMSE_min']} min")
    st.write(f"**Test MAE:** {info['test_MAE_min']} min")
    st.write(f"**Test R²:** {info['test_R2']}")
    st.caption(f"Trained on {info['train_rows']:,} NYC yellow taxi trips (March 2016).")

col1, col2 = st.columns(2)
with col1:
    p_lat, p_lon = place_input("Pickup", "Times Square")
with col2:
    d_lat, d_lon = place_input("Dropoff", "JFK Airport")

col3, col4 = st.columns(2)
with col3:
    trip_date = st.date_input("Date", date(2016, 3, 15))
with col4:
    trip_time = st.time_input("Pickup time", time(17, 30))

col5, col6 = st.columns(2)
with col5:
    passengers = st.slider("Passengers", 1, 6, 1)
with col6:
    vendor = st.selectbox("Taxi company (VendorID)", [1, 2], index=1)

airport_rate = st.checkbox("JFK flat fare (RatecodeID = 2)", value=False)

if st.button("Predict trip duration", type="primary"):
    # build one row with the same column names as the raw TLC data,
    # then use the SAME build_features() the model was trained with
    trip = pd.DataFrame([{
        "tpep_pickup_datetime": datetime.combine(trip_date, trip_time),
        "pickup_latitude": p_lat, "pickup_longitude": p_lon,
        "dropoff_latitude": d_lat, "dropoff_longitude": d_lon,
        "passenger_count": passengers,
        "VendorID": vendor,
        "RatecodeID": 2.0 if airport_rate else 1.0,
        "store_and_fwd_flag": "N",
    }])
    features = build_features(trip)

    # same clipping as in the notebook (model was trained on 1-180 min trips)
    minutes = float(np.clip(np.expm1(model.predict(features)), 1, 180)[0])
    km = float(haversine_km(p_lat, p_lon, d_lat, d_lon))

    if km < 0.05:
        st.warning("Pickup and dropoff are the same place - pick two different places.")
    else:
        st.success(f"Estimated trip duration: **{minutes:.0f} minutes**")
        st.caption(f"Straight-line distance: {km:.1f} km | "
                   f"typical error of the model: ±{info['test_MAE_min']} min")
        st.map(pd.DataFrame({"lat": [p_lat, d_lat], "lon": [p_lon, d_lon]}))
        st.write(f"Average speed: {km / (minutes / 60):.1f} km/h (straight-line)")
