import pandas as pd
import streamlit as st
import joblib

# Load the pipeline (Ensure this file is in the same folder as this script)
model = joblib.load("fraud_detection_model.pkl")

st.title("Financial Fraud Detector App")
st.markdown("This app uses a machine learning model to predict whether a financial transaction is fraudulent or not. Please input the transaction details below:")

st.divider()

transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEPOSIT"])
amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0)

oldbalanceOrg = st.number_input("Old Balance of Origin(Sender) Account", min_value=0.0, value=10000.0)
newbalanceOrig = st.number_input("New Balance of Origin(Sender) Account", min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("Old Balance of Destination(Receiver) Account", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("New Balance of Destination(Receiver) Account", min_value=0.0, value=0.0)

if st.button("Predict"):
    
    # We pass the raw string (transaction_type) directly into the dataframe.
    # The pipeline's internal ColumnTransformer will handle the encoding automatically.
    input_data = pd.DataFrame({
        "type": [transaction_type], 
        "amount": [amount],
        "oldbalanceOrg": [oldbalanceOrg],
        "newbalanceOrig": [newbalanceOrig],
        "oldbalanceDest": [oldbalanceDest],
        "newbalanceDest": [newbalanceDest]
    })
    
    prediction = model.predict(input_data)
    
    if prediction[0] == 1:
        st.error("The transaction is predicted to be fraudulent.")
    else:
        st.success("The transaction is predicted to be legitimate.")