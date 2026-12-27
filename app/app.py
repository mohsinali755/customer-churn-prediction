
import streamlit as st
import requests
import pandas as pd

# FastAPI URL
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction App")
st.write("Enter customer details to predict churn probability.")

# Check API connection
try:
    response = requests.get(f"{API_URL}/models", timeout=5)
    response.raise_for_status()
    available_models = response.json()["available_models"]
except requests.exceptions.RequestException:
    st.error("Cannot connect to the prediction API. Please start FastAPI.")
    st.stop()

# Model selection
model_choice = st.selectbox(
    "Choose Model",
    available_models
)

# Customer information
st.subheader("Customer Information")

gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.slider("Tenure (months)", 0, 72)

phoneservice = st.selectbox("Phone Service", ["Yes", "No"])

multiplelines = st.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

onlinesecurity = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

onlinebackup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

deviceprotection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

techsupport = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

streamingtv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

streamingmovies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=200.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    max_value=10000.0
)

# Prediction
if st.button("Predict Churn", type="primary"):

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phoneservice,
        "MultipleLines": multiplelines,
        "InternetService": internet,
        "OnlineSecurity": onlinesecurity,
        "OnlineBackup": onlinebackup,
        "DeviceProtection": deviceprotection,
        "TechSupport": techsupport,
        "StreamingTV": streamingtv,
        "StreamingMovies": streamingmovies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    request_data = {
        "model_name": model_choice,
        "customer": customer_data
    }

    try:
        with st.spinner("Predicting customer churn..."):

            api_response = requests.post(
                f"{API_URL}/predict",
                json=request_data,
                timeout=30
            )

            api_response.raise_for_status()
            result = api_response.json()

        st.subheader("Prediction Results")

        probability = result["churn_probability"]

        st.metric(
            "Churn Probability",
            f"{probability * 100:.1f}%"
        )

        st.progress(probability)

        if result["prediction"] == 1:
            st.error("Customer is predicted to churn.")
        else:
            st.success("Customer is predicted to stay.")

        st.write(
            f"**Risk Level:** {result['risk_level']}"
        )

        st.write(
            f"**Model Used:** {result['model_used']}"
        )

    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")
