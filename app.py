import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
import streamlit as st
from datetime import date, time, timedelta, datetime
import pickle

today = date.today()

# Load the Model and other pkl file
with open('model_xg.pkl', 'rb') as file:
    model = pickle.load(file)

with open('encoder.pkl', 'rb') as file:
    one_hot_encoder: OneHotEncoder = pickle.load(file)

with open('imputer_stops.pkl', 'rb') as file:
    Imputer = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

## Streamlit app
st.title('Flight Price Prediction')

# --- User Input ---
total_stops = st.selectbox('Total_Stops', [0, 1, 2, 3, 4])

# IMPORTANT: categories_ is a list: [Airline_cats, Source_cats, Destination_cats]
airline_cats, source_cats, dest_cats = one_hot_encoder.categories_

Airline = st.selectbox('Airline', airline_cats)
Source = st.selectbox('Source', source_cats)
Destination = st.selectbox('Destination', dest_cats)

Date_of_Journey = st.date_input('Date_Journey', value=today)

Departure_Time = st.time_input(
    'Dep_Time',
    value=time(0, 0),
    step=timedelta(hours=2, minutes=30)
)
Arrival_Time = st.time_input(
    'Arrival_Time',
    value=time(0, 0),
    step=timedelta(hours=2, minutes=30)
)

# --- Duration calculation ---
journey_date = date.today()
dep_dt = datetime.combine(journey_date, Departure_Time)
arr_dt = datetime.combine(journey_date, Arrival_Time)

if arr_dt <= dep_dt:
    arr_dt += timedelta(days=1)

duration = arr_dt - dep_dt
total_seconds = duration.total_seconds()
hours, remainder = divmod(int(total_seconds), 3600)
minutes, _ = divmod(remainder, 60)
duration_str = f"{hours:02d}:{minutes:02d}"

# --- Predict button ---
if st.button("Predict Price"):

    # 1. Prepare numeric input DataFrame
    input_data = pd.DataFrame([{
        'Total_Stops': int(total_stops),
        'Airline': Airline,
        'Date_Journey': Date_of_Journey.day,
        'Month_Journey': Date_of_Journey.month,
        'Year_Journey': Date_of_Journey.year,
        'Source': Source,
        'Destination': Destination,
        'Dep_hours': Departure_Time.hour,
        'Dep_Minutes': Departure_Time.minute,
        'Arrival_Hours': Arrival_Time.hour,
        'Arrival_Minutes': Arrival_Time.minute,
        'Duration_hours': hours,
        'Duration_Minutes': minutes,
    }])

    # 2. One-hot encode categorical columns
    X_cat = input_data[['Airline', 'Source', 'Destination']]
    one_encoded = one_hot_encoder.transform(X_cat)
    one_encode_df = pd.DataFrame(
        one_encoded.toarray(),
        columns=one_hot_encoder.get_feature_names_out(['Airline', 'Source', 'Destination']),
        index=input_data.index
    )

    # 3. Combine numeric + OHE, drop original cat columns
    input_df = pd.concat(
        [input_data.drop(['Airline', 'Source', 'Destination'], axis=1), one_encode_df],
        axis=1
    )

    # 4. Align columns to what scaler/model expect
    expected_cols = list(scaler.feature_names_in_)
    input_aligned = input_df.reindex(columns=expected_cols, fill_value=0)

    # 5. Scale
    input_scaled = scaler.transform(input_aligned)

    # 6. Predict
    pred_array = model.predict(input_scaled)
    pred_price = float(pred_array[0])

    # 7. Display result
    st.subheader("Prediction")
    st.write(f"Flight duration: **{duration_str}** (hh:mm)")
    st.write(f"Estimated price: **₹ {pred_price:,.0f}**")











