# app/streamlit_app.py
# Author: Arohi Raj
# ⚡ Smart Hybrid AI EV Range Predictor

import streamlit as st
import joblib
import numpy as np
import os

# Optional API imports (for weather and route data)
try:
    from src.api_utils import get_weather_data, get_route_data
    api_available = True
except ImportError:
    api_available = False

# -------------------------------
# 1️⃣ Load Model & Scaler
# -------------------------------
MODEL_PATH = "../models/ev_range_model.pkl"
SCALER_PATH = "../models/scaler.pkl"

# Streamlit App Settings
st.set_page_config(page_title="⚡ EV Range Predictor", layout="wide")

# Check model files
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found! Please run `model_train.py` to generate it.")
    st.stop()
if not os.path.exists(SCALER_PATH):
    st.error("❌ Scaler file not found! Please train the model first.")
    st.stop()

# Try to load optional CSS for styling
css_path = "assets/style.css"
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# App Title
st.title("⚡ Smart AI EV Range Predictor")
st.markdown("Predict your EV’s range with AI, live weather, and route data 🌦️🗺️")

# -------------------------------
# 2️⃣ Sidebar Inputs
# -------------------------------
st.sidebar.header("🔧 Input Parameters")

city = st.sidebar.text_input("🌍 City", "Pune")
origin = st.sidebar.text_input("📍 Origin", "Pune")
destination = st.sidebar.text_input("🏁 Destination", "Mumbai")
soc = st.sidebar.slider("🔋 Battery SOC (%)", 0, 100, 80)
speed = st.sidebar.slider("🏎️ Average Speed (km/h)", 20, 120, 60)
traffic = st.sidebar.slider("🚦 Traffic Intensity (0–10)", 0, 10, 3)
elevation = st.sidebar.slider("⛰️ Elevation (m)", 0, 1000, 150)
temp_manual = st.sidebar.slider("🌡️ Temperature (°C)", -5, 45, 25)

# -------------------------------
# 3️⃣ Prediction Logic
# -------------------------------
if st.button("🔮 Predict Range"):

    # Load trained model and scaler
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Fetch live API data (if available)
    if api_available:
        try:
            weather = get_weather_data(city)
            route = get_route_data(origin, destination)
            temp = weather.get("temperature", temp_manual)
            distance = route.get("distance_km", 100)
        except Exception:
            temp = temp_manual
            distance = 100
    else:
        temp = temp_manual
        distance = 100

    # Prepare input data for model
    efficiency_factor = speed / (temp + 1)
    X_input = np.array([[soc, speed, temp, elevation, traffic, efficiency_factor]])
    X_scaled = scaler.transform(X_input)
    predicted = model.predict(X_scaled)[0]

    # Apply environmental adjustments
    adjustment = 1.0
    if temp > 35: adjustment -= 0.05
    elif temp < 10: adjustment -= 0.08
    if traffic > 7: adjustment -= 0.08
    if elevation > 500: adjustment -= 0.07

    final_range = predicted * adjustment

    # -------------------------------
    # 4️⃣ Display Results
    # -------------------------------
    st.success(f"🔋 Estimated Driving Range: **{final_range:.1f} km**")
    st.progress(min(final_range / distance, 1.0))

    # Helpful Warnings
    if temp > 35:
        st.warning("🔥 Hot weather may reduce battery efficiency.")
    elif temp < 10:
        st.warning("❄️ Cold weather can shorten driving range.")
    if traffic > 7:
        st.warning("🚦 Heavy traffic increases energy consumption.")
    if elevation > 500:
        st.warning("⛰️ Steep terrain reduces range.")

    # Status Note
    if api_available:
        st.caption("✅ Live data powered by Weather & Route APIs.")
    else:
        st.caption("⚙️ Running in offline mode (manual temperature input).")

