import streamlit as st
import requests

API_URL = "http://api:8000"   # Docker Compose service name
st.set_page_config(page_title="Equipment Health", layout="wide")
st.title("🔧 Predictive Maintenance Dashboard")

with st.sidebar:
    st.header("Sensor Inputs")
    temperature = st.slider("Temperature (°C)", 10.0, 200.0, 70.0)
    pressure = st.slider("Pressure", 0.0, 100.0, 40.0)
    vibration = st.slider("Vibration", 0.0, 6.0, 1.5)
    humidity = st.slider("Humidity (%)", 10.0, 95.0, 50.0)
    equipment = st.selectbox("Equipment", ["Turbine", "Compressor", "Pump"])
    location = st.selectbox("Location",
        ["Atlanta", "Chicago", "Houston", "New York", "San Francisco"])
    go = st.button("Predict", type="primary")

if go:
    payload = dict(temperature=temperature, pressure=pressure,
                   vibration=vibration, humidity=humidity,
                   equipment=equipment, location=location)
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        d = r.json()
    except requests.RequestException as e:
        st.error(f"API error: {e}")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Status", d["status"])
        col2.metric("Fault Probability", f"{d['fault_probability']:.2%}")
        col3.metric("Prediction", "FAULTY" if d["faulty"] else "NORMAL")
        if d["faulty"]:
            st.error("⚠️ Schedule maintenance — high fault risk.")
        else:
            st.success("✅ Equipment operating normally.")