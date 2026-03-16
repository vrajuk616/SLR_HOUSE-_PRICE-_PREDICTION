import streamlit as st
import joblib
import numpy as np

# Title
st.title("🏠 California House Price Prediction")

# Display image
st.image("HOUSE PHOTO.png", caption="House Price Prediction System", use_container_width=True)

# Load model and scaler
model = joblib.load("housing_model.pkl")
scaler = joblib.load("scaler.pkl")

st.header("Enter Housing Details")

MedInc = st.number_input("Median Income")
HouseAge = st.number_input("House Age")
AveRooms = st.number_input("Average Rooms")
AveBedrms = st.number_input("Average Bedrooms")
Population = st.number_input("Population")
AveOccup = st.number_input("Average Occupancy")
Latitude = st.number_input("Latitude")
Longitude = st.number_input("Longitude")

# Prediction button
if st.button("Predict House Price"):

    data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                      Population, AveOccup, Latitude, Longitude]])

    # Scale the input data
    data_scaled = scaler.transform(data)

    # Predict price
    prediction = model.predict(data_scaled)

    # Convert to dollars (dataset values are in $100,000 units)
    price_dollars = prediction[0] * 100000

    # Display result
    st.success(f"🏠 Estimated House Price: ${price_dollars:,.2f}")
    