import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
@st.cache_resource
def load_model():
    model_path = hf_hub_download(repo_id='YOUR_HF_USERNAME/wellness-tourism-model', filename='best_wellness_model.joblib')
    return joblib.load(model_path)

model = load_model()
st.title('Wellness Tourism Package Purchase Prediction')
st.write('Enter customer details to predict whether the customer is likely to purchase a package.')

age = st.number_input('Age', min_value=18, max_value=100, value=35)
city_tier = st.selectbox('City Tier', [1, 2, 3])
occupation = st.selectbox('Occupation', ['Salaried', 'Free Lancer', 'Small Business', 'Large Business'])
gender = st.selectbox('Gender', ['Female', 'Male'])
visiting = st.number_input('Number of people visiting', min_value=1, max_value=20, value=3)
star = st.selectbox('Preferred hotel rating', [3, 4, 5])
marital = st.selectbox('Marital status', ['Single', 'Married', 'Divorced'])
trips = st.number_input('Trips per year', min_value=0, max_value=50, value=3)
passport = st.selectbox('Passport (0 = No, 1 = Yes)', [0, 1])
car = st.selectbox('Own car (0 = No, 1 = Yes)', [0, 1])
children = st.number_input('Number of children visiting', min_value=0, max_value=int(visiting), value=min(1, int(visiting)))
designation = st.selectbox('Designation', ['Executive', 'Manager', 'Senior Manager', 'AVP', 'VP'])
income = st.number_input('Monthly income', min_value=0, value=25000, step=1000)

input_data = pd.DataFrame([{
    'Age': age, 'CityTier': city_tier, 'Occupation': occupation,
    'Gender': gender, 'NumberOfPersonVisiting': visiting,
    'PreferredPropertyStar': star, 'MaritalStatus': marital,
    'NumberOfTrips': trips, 'Passport': passport, 'OwnCar': car,
    'NumberOfChildrenVisiting': children, 'Designation': designation,
    'MonthlyIncome': income
}])

if st.button('Predict Purchase'):
    score = model.predict_proba(input_data)[0, 1]
    result = 'Likely to purchase' if score >= 0.5 else 'Unlikely to purchase'
    st.subheader('Prediction Result')
    st.success(result)
    st.write(f'Model score: {score:.2%}')
    st.caption('Based on historical package purchases; not a guarantee of Wellness package purchase.')