# Libraries
import joblib # to use the model and scaler
import pandas as pd # receive user input  in dataframe format
import streamlit as st # to build frontend 
from pathlib import Path  # help to access the files in a folder

# BASE =  Insurance_project
BASE = Path(__file__).parent  # to get the path of parent folder

# download the model using joblib
model = joblib.load(BASE/"artifacts"/"model.joblib")

# download the scaler_data = scaler & cols_to_scale
scaler_data = joblib.load(BASE/"artifacts"/"scaler.joblib")

scaler = scaler_data["scaler"]
scale_cols = scaler_data["cols_to_scale"]


# Converting categorical values to numeric values
categories = {
    "Insurance_Plan" : {"Bronze": 0, "Silver": 1, "Gold": 2},
    "Region" : {'Northwest':1, 'Southeast':2, 'Northeast':0, 'Southwest':3 },
    "BMI_Category" : {'Normal':0, 'Obesity':1, 'Overweight':2, 'Underweight':3},
    "Medical History" : {
        "Diabetes": 0,
        "High blood pressure": 1,
        "No Disease": 2,
        "Diabetes & High blood pressure": 3,
        "Thyroid": 4,
        "Heart disease": 5,
        "High blood pressure & Heart disease": 6,
        "Diabetes & Thyroid": 7,
        "Diabetes & Heart disease": 8,
              },
"Gender" : {"Female": 0, "Male": 1},
"Smoking_Status":{'No Smoking' : (0,0),'Regular' : (0,1),'Occasional':(1,0) },
'Employment_Status_Salaried' : {'Salaried':(1,0), 'Self-Employed':(0,1), 'Freelancer':(0,0)},

}

# Input -> convert category to numeric -> scale the values -> predict the output

cols_to_scale = ['Age', 'Region', 'Number Of Dependants', 'BMI_Category', 
       'Income_Lakhs', 'Medical History', 'Insurance_Plan',
        'Gender_Male', 
       'Smoking_Status_Occasional', 'Smoking_Status_Regular',
       'Employment_Status_Salaried', 'Employment_Status_Self-Employed']

st.title("Premium prediction for Life Insurance")
# receive the user data
with st.form("input"):
    age = st.number_input("Age", min_value=18, max_value=100, value=20)
    region = st.selectbox("Region", categories["Region"])
    dependents = st.number_input("Number of Dependants", min_value = 0, max_value = 5, value=0)
    bmi = st.selectbox("BMI Category", categories["BMI_Category"])
    income = st.number_input("Income", min_value = 0, max_value = 100, value = 10)
    history = st.selectbox("Medical History", categories["Medical History"])
    plan = st.selectbox("Insurance Plan", categories["Insurance_Plan"])
    gender = st.selectbox("Gender", categories["Gender"])
    smoking = st.selectbox("Smoking", categories["Smoking_Status"])
    employment = st.selectbox("Employment Status", categories["Employment_Status_Salaried"])
    submitted = st.form_submit_button("Submit the details")

#  convert the user input into dataframe format such a way that your ML model understand it
if submitted:
    data_df = pd.DataFrame([{
        "Age": age,
        "Region": categories["Region"][region],
        "Number Of Dependants": dependents,
        "BMI_Category": categories["BMI_Category"][bmi],
        "Income_Lakhs": income,
        "Medical History": categories["Medical History"][history],
        "Insurance_Plan": categories["Insurance_Plan"][plan],
        "Gender_Male": categories["Gender"][gender],
        "Smoking_Status_Occasional": categories["Smoking_Status"][smoking][0],
        "Smoking_Status_Regular": categories["Smoking_Status"][smoking][1],
        "Employment_Status_Salaried": categories["Employment_Status_Salaried"][employment][0],
        "Employment_Status_Self-Employed": categories["Employment_Status_Salaried"][employment][1]


    }])

    data_df[scale_cols] = scaler.transform(data_df[scale_cols])  # scale the values
    predicted_premium = model.predict(data_df)
    st.success(f"The predicted premium need to pay : {predicted_premium[0]}")