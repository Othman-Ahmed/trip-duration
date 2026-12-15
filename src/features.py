"""
Feature engineering for the trip duration project.

I put this in its own file because BOTH the notebook (training) and the
Streamlit app (prediction) need to build the exact same features.
If I wrote it twice, sooner or later the two copies would be different
and the model would get inputs it was never trained on.
"""

import numpy as np
import pandas as pd

# NYC rough bounding box. Anything outside this is a GPS error
# (we saw points at lat=0, lon=0 which is in the ocean near Africa!)
NYC_LAT_MIN, NYC_LAT_MAX = 40.50, 40.95
NYC_LON_MIN, NYC_LON_MAX = -74.30, -73.65

# Two airports: trips to/from them behave differently (highway, long, flat rate)
JFK = (40.6413, -73.7781)
LGA = (40.7769, -73.8740)


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line ("as the crow flies") distance on the earth, in km.
    We can't use the real driven distance (trip_distance) as a feature
    because the taxi meter only knows it AFTER the trip ends."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def manhattan_km(lat1, lon1, lat2, lon2):
    """Manhattan streets are a grid, so the car can't drive diagonally.
    Distance = north/south part + east/west part."""
    return haversine_km(lat1, lon1, lat2, lon1) + haversine_km(lat2, lon1, lat2, lon2)


def bearing_deg(lat1, lon1, lat2, lon2):
    """Direction of the trip (0 = north, 90 = east ...).
    Going uptown vs. crosstown can take different times."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def near(lat, lon, point, km=2.0):
    """1 if the point is within `km` of an airport, else 0."""
    return (haversine_km(lat, lon, point[0], point[1]) < km).astype(int)


def build_features(df):
    """Takes a dataframe that has the pickup datetime + coordinates + a few
    trip info columns and returns a new dataframe with the model features.
    Only uses things we know at the START of the trip."""
    out = pd.DataFrame(index=df.index)

    t = pd.to_datetime(df["tpep_pickup_datetime"])
    out["hour"] = t.dt.hour
    out["weekday"] = t.dt.day_of_week      # 0 = Monday ... 6 = Sunday
    out["day"] = t.dt.day
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    # rush hour = weekday mornings 7-9 and evenings 16-19
    out["is_rush_hour"] = (
        (out["is_weekend"] == 0)
        & (out["hour"].between(7, 9) | out["hour"].between(16, 19))
    ).astype(int)

    plat, plon = df["pickup_latitude"], df["pickup_longitude"]
    dlat, dlon = df["dropoff_latitude"], df["dropoff_longitude"]
    out["pickup_latitude"] = plat
    out["pickup_longitude"] = plon
    out["dropoff_latitude"] = dlat
    out["dropoff_longitude"] = dlon

    out["haversine_km"] = haversine_km(plat, plon, dlat, dlon)
    out["manhattan_km"] = manhattan_km(plat, plon, dlat, dlon)
    out["bearing"] = bearing_deg(plat, plon, dlat, dlon)

    out["airport_trip"] = (
        near(plat, plon, JFK) | near(dlat, dlon, JFK)
        | near(plat, plon, LGA) | near(dlat, dlon, LGA)
    ).astype(int)

    out["passenger_count"] = df["passenger_count"]
    out["VendorID"] = df["VendorID"].astype(str)
    out["RatecodeID"] = df["RatecodeID"].astype(str)
    out["store_and_fwd_flag"] = df["store_and_fwd_flag"].astype(str)
    return out


# the columns the model uses, split by type (used by the ColumnTransformer)
NUMERIC_FEATURES = [
    "hour", "weekday", "day", "is_weekend", "is_rush_hour",
    "pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude",
    "haversine_km", "manhattan_km", "bearing", "airport_trip", "passenger_count",
]
CATEGORICAL_FEATURES = ["VendorID", "RatecodeID", "store_and_fwd_flag"]
