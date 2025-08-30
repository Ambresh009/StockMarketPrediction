import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load the models and scalers
with open('./models/SIGNATURE_H_RF_model.pkl', 'rb') as pickle_model_file_day:
    model= pickle.load(pickle_model_file_day)

with open('./models/SIGNATURE_H_RF_ST_model.pkl', 'rb') as pickle_st_file_day:
    st_model = pickle.load(pickle_st_file_day)



# Streamlit UI
st.title("Stock Price Prediction")

# Input fields for stock data
opens = st.text_input("Enter opening price")
High = st.text_input("Enter high price")
Low = st.text_input("Enter low price")
AdjClose = st.text_input("Enter adjusted close price")
Volume = st.text_input("Enter volume")

# Select box for prediction type


if st.button('Submit'):
    try:
        predict_data = np.array([[float(opens), float(High), float(Low), float(AdjClose), int(Volume)]])
        st_predict_data = st_model.transform(predict_data)
        predictionPrice = model.predict(st_predict_data)
        st.success(f"Predicted  Closing Price: {predictionPrice[0]}")
    except ValueError:
        st.error("Please enter valid numeric values for all fields.")

# Note: Ensure that you have saved your models with appropriate filenames like 'SUZLON_RF_model_day.pkl', 'SUZLON_RF_model_week.pkl', and 'SUZLON_RF_model_month.pkl'
#streamlit run testing.py