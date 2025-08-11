import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


try:
    pipeline = joblib.load('model.joblib')
except FileNotFoundError:
    st.error("Error: The model file 'model.joblib' was not found. "
             "Please ensure you have saved your trained model correctly.")
    st.stop()


st.set_page_config(page_title="Airbnb Price Predictor", layout="centered")

st.title("🏡 Airbnb Price Predictor")
st.markdown("Use the sliders and select boxes to get a price prediction for your listing.")

st.sidebar.header("Listing Details")

# Sliders 
accommodates = st.sidebar.slider("Number of Guests", min_value=1, max_value=16, value=2, step=1)
bedrooms = st.sidebar.slider("Number of Bedrooms", min_value=1, max_value=10, value=1, step=1)
beds = st.sidebar.slider("Number of Beds", min_value=1, max_value=10, value=1, step=1)
bathrooms = st.sidebar.slider("Number of Bathrooms", min_value=1.0, max_value=5.0, value=1.0, step=0.5)

# Select box
room_type = st.sidebar.selectbox("Room Type", options=['Entire home/apt', 'Private room', 'Shared room'])
property_type = st.sidebar.selectbox("Property Type", options=['House','Apartment','Condominium','Villa','Bed & Breakfast','Townhouse','Entire Floor','Loft','Guesthouse','Boat','Dorm','Other'])
bed_type = st.sidebar.selectbox("Bed Type", options=['Real Bed', 'Pull-out Sofa', 'Futon', 'Airbed'])
city = st.sidebar.selectbox("City", options=[
 'boston',
 'roslindale',
 'jamaica plain',
 'roxbury crossing',
 'mission hill',
 'east boston',
 'charlestown',
 'somerville',
 'brighton',
 'brookline',
 'west roxbury',
 'mattapan',
 'dorchester',
 'allston',
 'cambridge'])
neighbourhood = st.sidebar.selectbox("Neighbourhood", options=['Roslindale',
 'Jamaica Plain',
 'Mission Hill',
 'Fenway/Kenmore',
 'Back Bay',
 'Leather District',
 'Chinatown',
 'North End',
 'Roxbury',
 'South End',
 'East Boston',
 'South Boston',
 'Charlestown',
 'West End',
 'Beacon Hill',
 'Theater District',
 'Downtown Crossing',
 'Downtown',
 'Government Center',
 'Financial District',
 'Allston-Brighton',
 'West Roxbury',
 'Chestnut Hill',
 'Hyde Park',
 'Dorchester',
 'Mattapan',
 'Cambridge',
 'Somerville',
 'Brookline'])



# --- prediction based on user input ---
user_input_df = pd.DataFrame({
    'accommodates': [accommodates],
    'bedrooms': [bedrooms],
    'beds': [beds],
    'bathrooms': [bathrooms],
    'room_type': [room_type],
    'property_type': [property_type],
    'bed_type': [bed_type],
    'city': [city],
    'neighbourhood': [neighbourhood],
    'extra_people': [0],
    'guests_included': [1],
    'number_of_reviews': [50] # Or a value that represents the average for your data
})

if st.sidebar.button("Predict Price"):
    try:
        # Use the loaded pipeline to make a prediction
        predicted_price = pipeline.predict(user_input_df)[0]
        
        # Display the prediction in a clear, formatted way
        st.subheader("Predicted Price")
        st.success(f"The estimated price per night is: **${predicted_price:.2f}**")
        st.balloons()
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.info("Check if all the features your model was trained on are present in the 'user_input_df'.")

# --- 5. Include Graphical Output ---
st.markdown("---")
st.subheader("Model Performance Visualization")
st.write("This plot shows the model's predicted prices against the actual prices from a small sample of the test data. A good model would have all points close to the red diagonal line.")

try:
    test_predictions_df = pd.read_csv('test_predictions.csv')
    y_test_sample = test_predictions_df['y_test']
    y_pred_sample = test_predictions_df['y_pred']

    max_price = max(y_test_sample.max(), y_pred_sample.max())

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(x=y_test_sample, y=y_pred_sample, ax=ax, alpha=0.7)
    ax.plot([0, max_price], [0, max_price], 'r--', lw=2)
    ax.set_title("Actual vs. Predicted Prices")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_xlim(0, max_price + 50)
    ax.set_ylim(0, max_price + 50)
    ax.grid(True)
    st.pyplot(fig)
except FileNotFoundError:
    st.error("Not sketchable")

