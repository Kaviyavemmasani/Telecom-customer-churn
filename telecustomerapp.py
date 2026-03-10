import streamlit as st
import pandas as pd
import numpy as np
from joblib import dump, load
from sklearn.linear_model import LogisticRegression

required_fields = ['SeniorCitizen',
'Partner',
'Dependents',
'tenure',
'MultipleLines',
'OnlineSecurity',
'OnlineBackup',
'DeviceProtection',
'TechSupport',
'Contract',
'PaperlessBilling',
'InternetService',
'PaymentMethod']


model = load('tele_customer_model.joblib')


def get_categories_for_feature(feature):
    categories_dict = {
        'MultipleLines': ['No phone service', 'No', 'Yes'],
        'OnlineSecurity': ['No internet service', 'No', 'Yes'],
        'OnlineBackup': ['No internet service', 'No', 'Yes'],
        'DeviceProtection': ['No internet service', 'No', 'Yes'],
        'TechSupport': ['No internet service', 'No', 'Yes'],
        'Contract': ['Month-to-month', 'One year', 'Two year'],
        'InternetService': ['DSL', 'Fiber optic', 'No'],
        'PaymentMethod': ['Bank transfer (automatic)', 'Credit card (automatic)', 
                          'Electronic check', 'Mailed check'],
        'PaperlessBilling': ['Yes', 'No'],
        'Partner': ['Yes', 'No'],
        'Dependents': ['Yes', 'No']
    }
    return categories_dict.get(feature, [])







st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn probability.")


input_data = {}
input_data['SeniorCitizen'] = st.selectbox("Is the customer a senior citizen?", ['Yes', 'No'])
input_data['Partner'] = st.selectbox("Does the customer have a partner?", ['Yes', 'No'])
input_data['Dependents'] = st.selectbox("Does the customer have dependents?", ['Yes', 'No'])
input_data['tenure'] = st.number_input("Tenure (in months):", min_value=0, max_value=72, value=0)
input_data['MultipleLines'] = st.selectbox("Multiple Lines:", get_categories_for_feature('MultipleLines'))
input_data['OnlineSecurity'] = st.selectbox("Online Security:", get_categories_for_feature('OnlineSecurity'))
input_data['OnlineBackup'] = st.selectbox("Online Backup:", get_categories_for_feature('OnlineBackup'))
input_data['DeviceProtection'] = st.selectbox("Device Protection:", get_categories_for_feature('DeviceProtection'))
input_data['TechSupport'] = st.selectbox("Tech Support:", get_categories_for_feature('TechSupport'))
input_data['Contract'] = st.selectbox("Contract Type:", get_categories_for_feature('Contract'))
input_data['PaperlessBilling'] = st.selectbox("Paperless Billing:", ['Yes', 'No'])
input_data['InternetService'] = st.selectbox("Internet Service:", get_categories_for_feature('InternetService'))
input_data['PaymentMethod'] = st.selectbox("Payment Method:", get_categories_for_feature('PaymentMethod'))


model_cols = ['SeniorCitizen',
 'Partner',
 'Dependents',
 'tenure',
 'MultipleLines',
 'OnlineSecurity',
 'OnlineBackup',
 'DeviceProtection',
 'TechSupport',
 'Contract',
 'PaperlessBilling',
 'InternetService_Fiber optic',
 'InternetService_No',
 'PaymentMethod_Credit card (automatic)',
 'PaymentMethod_Electronic check',
 'PaymentMethod_Mailed check']

dict_encoded_values = {
    'SeniorCitizen': {'Yes': 1, 'No': 0},
    'Partner': {'Yes': 1, 'No': 0},
    'Dependents': {'Yes': 1, 'No': 0},
    'PaperlessBilling': {'Yes': 1, 'No': 0},
    'MultipleLines': {'No phone service': 0, 'No': 1, 'Yes': 2},
    'OnlineSecurity': {'No internet service': 0, 'No': 1, 'Yes': 2},
    'OnlineBackup': {'No internet service': 0, 'No': 1, 'Yes': 2},
    'DeviceProtection': {'No internet service': 0, 'No': 1, 'Yes': 2},
    'TechSupport': {'No internet service': 0, 'No': 1, 'Yes': 2},
    'Contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
    'InternetService': {'DSL': 0, 'Fiber optic': 1, 'No': 2},
    'PaymentMethod': {'Bank transfer (automatic)': 0, 'Credit card (automatic)': 1, 
                      'Electronic check': 2, 'Mailed check': 3},
}

def preprocess_input(input_data):

    input_data['SeniorCitizen'] = dict_encoded_values['SeniorCitizen'][input_data['SeniorCitizen']]
    input_data['Partner'] = dict_encoded_values['Partner'][input_data['Partner']]
    input_data['Dependents'] = dict_encoded_values['Dependents'][input_data['Dependents']]
    input_data['PaperlessBilling'] = dict_encoded_values['PaperlessBilling'][input_data['PaperlessBilling']]
    input_data['MultipleLines'] = dict_encoded_values['MultipleLines'][input_data['MultipleLines']]
    input_data['OnlineSecurity'] = dict_encoded_values['OnlineSecurity'][input_data['OnlineSecurity']]
    input_data['OnlineBackup'] = dict_encoded_values['OnlineBackup'][input_data['OnlineBackup']]
    input_data['DeviceProtection'] = dict_encoded_values['DeviceProtection'][input_data['DeviceProtection']]
    input_data['TechSupport'] = dict_encoded_values['TechSupport'][input_data['TechSupport']]
    input_data['Contract'] = dict_encoded_values['Contract'][input_data['Contract']]
    
    if input_data['InternetService'] == "DSL":
        input_data['InternetService_Fiber optic'] = 0
        input_data['InternetService_No'] = 0
    elif input_data['InternetService'] == "Fiber optic":
        input_data['InternetService_Fiber optic'] = 1
        input_data['InternetService_No'] = 0
    else:  # No 
        input_data['InternetService_Fiber optic'] = 0
        input_data['InternetService_No'] = 1
    
    if input_data['PaymentMethod'] == 'Bank transfer (automatic)':
        input_data['PaymentMethod_Credit card (automatic)'] = 0
        input_data['PaymentMethod_Electronic check'] = 0
        input_data['PaymentMethod_Mailed check'] = 0
    elif input_data['PaymentMethod'] == 'Credit card (automatic)':
        input_data['PaymentMethod_Credit card (automatic)'] = 1
        input_data['PaymentMethod_Electronic check'] = 0
        input_data['PaymentMethod_Mailed check'] = 0
    elif input_data['PaymentMethod'] == 'Electronic check':
        input_data['PaymentMethod_Credit card (automatic)'] = 0
        input_data['PaymentMethod_Electronic check'] = 1
        input_data['PaymentMethod_Mailed check'] = 0
    else:  # Mailed check
        input_data['PaymentMethod_Credit card (automatic)'] = 0
        input_data['PaymentMethod_Electronic check'] = 0
        input_data['PaymentMethod_Mailed check'] = 1

    return [input_data[field] for field in model_cols]


if st.button("Predict Churn Probability"):
    processed_input = preprocess_input(input_data)
    input_array = np.array(processed_input).reshape(1, -1)
    churn_probability = model.predict_proba(input_array)[0][1]
    st.write(f"Predicted Churn Probability: {churn_probability:.2f}")

