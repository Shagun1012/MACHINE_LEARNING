
import streamlit as st
import pickle
import pandas as pd

# Load Saved Files

model = pickle.load(open('job_model.pkl', 'rb'))
le = pickle.load(open('label_encoder.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

# App UI

st.title("Career Role Prediction System")
st.write("Select your skills/interests (0 = No, 1 = Yes)")

# User Input

input_data = {}

for col in columns:
    input_data[col] = st.selectbox(col, [0, 1])

# Convert to DataFrame

    input_df = pd.DataFrame([input_data])

# Prediction

if st.button("Predict Role"):
    prediction = model.predict(input_df)
    result = le.inverse_transform(prediction)


st.success(f"Predicted Role: {result[0]}")

