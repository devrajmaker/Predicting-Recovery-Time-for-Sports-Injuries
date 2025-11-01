import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")

# Title of the Streamlit app
st.title("🏥 Predict Recovery Time for Sports Players")

# Input fields for player data
st.header("Player Information")
player_age = st.number_input("Player Age", min_value=18, max_value=100, value=25)
bmi = st.number_input("Player BMI", min_value=10.0, max_value=50.0, value=22.5)
previous_injuries = st.number_input("Previous Injuries", min_value=0, max_value=10, value=1)
training_intensity = st.slider("Training Intensity", min_value=0.0, max_value=1.0, value=0.7)

# When the user clicks the "Predict Recovery Time" button
if st.button("Predict Recovery Time"):
    try:
        # Create DataFrame for input
        input_data = pd.DataFrame({
            "Player_Age": [player_age],
            "BMI": [bmi],
            "Previous_Injuries": [previous_injuries],
            "Training_Intensity": [training_intensity]
        })

        # Load the trained model
        model = joblib.load("recovery_time_model.pkl")

        # Optional: Check feature names
        if hasattr(model, "feature_names_in_"):
            expected = list(model.feature_names_in_)
            if list(input_data.columns) != expected:
                st.error(f"Column mismatch. Expected: {expected}, Got: {list(input_data.columns)}")
            else:
                prediction = model.predict(input_data)
                st.success(f"🩺 Predicted Recovery Time: {prediction[0]:.2f} days")
        else:
            prediction = model.predict(input_data)
            st.success(f"🩺 Predicted Recovery Time: {prediction[0]:.2f} days")

        # Feature Importance Chart
        if hasattr(model, "feature_importances_"):
            st.subheader("🔍 Feature Importance")
            fig, ax = plt.subplots()
            ax.barh(input_data.columns, model.feature_importances_, color="teal")
            ax.set_xlabel("Importance Score")
            ax.set_title("Feature Importance in Prediction")
            st.pyplot(fig)

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

# Optional: Data sample and EDA
st.subheader("📊 Explore Dataset")
if st.checkbox("Show Sample Data & Distribution"):
    try:
        data = pd.read_csv("injury_data.csv")
        st.write(data.head())

        st.subheader("Recovery Time Distribution")
        fig2, ax2 = plt.subplots()
        sns.histplot(data["Recovery_Time"], kde=True, ax=ax2, color="skyblue")
        st.pyplot(fig2)
    except Exception as e:
        st.warning("Couldn't load data. Please ensure 'injury_data.csv' exists.")

# Project Description
st.subheader("📌 About this Project")
st.write("""
This web app predicts the **recovery time** for injured sports players using a trained machine learning model.
It considers:
- Age of the player
- BMI (Body Mass Index)
- Number of previous injuries
- Training intensity level

The model is built using **Random Forest Regressor**.
""")

