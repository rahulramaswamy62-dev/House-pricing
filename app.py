import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model and preprocessor
# Ensure 'house_price_model.pkl' is in the same directory as this app.py file
model_pipeline = joblib.load('house_price_model.pkl')

st.set_page_config(page_title="Indian House Price Predictor", layout="centered")

st.title("🏡 Indian House Price Predictor")
st.markdown("--- Developed by your friendly AI --- 🤖")

st.write("This application predicts house prices in Lakhs (INR) based on various features using a Machine Learning model trained on synthetic data.")

st.header("Enter House Details:")

# Input fields
size_sqft = st.slider("Size in Square Feet", min_value=500, max_value=5000, value=1200, step=50)
num_bedrooms = st.slider("Number of Bedrooms", min_value=1, max_value=6, value=2, step=1)
num_bathrooms = st.slider("Number of Bathrooms", min_value=1, max_value=4, value=2, step=1)
location_options = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Kolkata']
location = st.selectbox("Location", options=location_options)

if st.button("Predict Price"): 
    # Create a DataFrame from user inputs
    input_data = pd.DataFrame([[size_sqft, num_bedrooms, num_bathrooms, location]],
                                columns=['size_sqft', 'num_bedrooms', 'num_bathrooms', 'location'])
    
    # Make prediction
    prediction_lakhs = model_pipeline.predict(input_data)[0]
    
    # Display the prediction
    st.success(f"Predicted House Price: **₹ {prediction_lakhs:,.2f} Lakhs**")
    st.info("*(This prediction is based on a synthetic dataset and should be used for illustrative purposes only.)*")

st.markdown("---")
st.markdown("**How to run this app:**")
st.markdown("1. Ensure you have `streamlit`, `pandas`, `scikit-learn`, and `joblib` installed (`pip install streamlit pandas scikit-learn joblib`).")
st.markdown("2. Save the above code as `app.py`.")
st.markdown("3. Make sure `house_price_model.pkl` is in the same directory.")
st.markdown("4. Open your terminal, navigate to the directory, and run: `streamlit run app.py`")
