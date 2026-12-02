
import streamlit as st
import joblib
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_model.pkl")

saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
features = saved_data["features"]

st.title("Smart Traffic Prediction System")
st.write("Predict traffic volume using Machine Learning")

temp = st.number_input("Temperature (Kelvin)", value=288.0)
rain = st.number_input("Rainfall (mm)", min_value=0.0, value=0.0)
snow = st.number_input("Snowfall (mm)", min_value=0.0, value=0.0)
clouds = st.slider("Cloud Coverage", 0, 100, 40)

hour = st.slider("Hour", 0, 23, 17)
day = st.slider("Day", 1, 31, 15)
month = st.slider("Month", 1, 12, 12)
weekday = st.slider("Weekday (Monday=0)", 0, 6, 1)

if st.button("Predict Traffic"):
    input_data = pd.DataFrame(
        [[temp, rain, snow, clouds, hour, day, month, weekday]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Traffic: {max(0, round(prediction))} vehicles/hour"
    )
