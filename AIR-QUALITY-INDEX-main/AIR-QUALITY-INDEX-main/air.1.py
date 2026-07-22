import streamlit as st
import pandas as pd
import pickle

# ---------------------------
# Load Model
# ---------------------------
with open("lightgbm_model.pkl", "rb") as file:
    model = pickle.load(file)

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_csv("city_day.csv")

# Remove unused columns
X = df.drop(columns=["AQI", "AQI_Bucket", "Date"])

st.set_page_config(page_title="AQI Prediction", layout="wide")

st.title("🌍 Air Quality Index (AQI) Prediction")
st.write("Enter the pollutant values to predict AQI.")

# ---------------------------
# User Input
# ---------------------------
input_data = {}

for col in X.columns:

    if X[col].dtype == "object":
        options = sorted(df[col].dropna().unique())
        input_data[col] = st.selectbox(col, options)

    else:
        value = float(df[col].median())
        minimum = float(df[col].min())
        maximum = float(df[col].max())

        input_data[col] = st.number_input(
            col,
            min_value=minimum,
            max_value=maximum,
            value=value
        )

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict AQI"):

    input_df = pd.DataFrame([input_data])

    # One-hot encoding
    input_df = pd.get_dummies(input_df)

    # Match training columns
    input_df = input_df.reindex(columns=model.feature_name_, fill_value=0)

    prediction = model.predict(input_df)[0]

    st.success(f"Predicted AQI : {prediction:.2f}")

    # AQI Category
    if prediction <= 50:
        category = "Good 😊"
    elif prediction <= 100:
        category = "Satisfactory 🙂"
    elif prediction <= 200:
        category = "Moderate 😐"
    elif prediction <= 300:
        category = "Poor 😷"
    elif prediction <= 400:
        category = "Very Poor 🚨"
    else:
        category = "Severe ☠️"

    st.subheader(f"Category: {category}")
