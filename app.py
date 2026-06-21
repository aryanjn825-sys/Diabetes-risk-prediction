import streamlit as st
import numpy as np
import joblib

# LOAD MODEL & SCALER

model = joblib.load("xgb_diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# PAGE CONFIG

st.set_page_config(
    page_title="Diabetes Risk Prediction System",
    page_icon="🩺",
    layout="wide"
)

# TITLE

st.title("🩺 Diabetes Risk Prediction System")

st.markdown("""
Predict the likelihood of Diabetes using Machine Learning and Health Indicators.
""")

# SIDEBAR

st.sidebar.header("Patient Information")

# INPUTS

HighBP = st.sidebar.selectbox(
    "High Blood Pressure",
    ["No", "Yes"]
)
HighBP = 1 if HighBP == "Yes" else 0

HighChol = st.sidebar.selectbox(
    "High Cholesterol",
    ["No", "Yes"]
)
HighChol = 1 if HighChol == "Yes" else 0

CholCheck = st.sidebar.selectbox(
    "Cholesterol Check",
    ["No", "Yes"]
)
CholCheck = 1 if CholCheck == "Yes" else 0

BMI = st.sidebar.number_input(
    "BMI",
    min_value=10.0,
    max_value=100.0,
    value=25.0
)

Smoker = st.sidebar.selectbox(
    "Smoker",
    ["No", "Yes"]
)
Smoker = 1 if Smoker == "Yes" else 0

Stroke = st.sidebar.selectbox(
    "History of Stroke",
    ["No", "Yes"]
)
Stroke = 1 if Stroke == "Yes" else 0

HeartDiseaseorAttack = st.sidebar.selectbox(
    "Heart Disease / Attack",
    ["No", "Yes"]
)
HeartDiseaseorAttack = 1 if HeartDiseaseorAttack == "Yes" else 0

PhysActivity = st.sidebar.selectbox(
    "Physical Activity",
    ["No", "Yes"]
)
PhysActivity = 1 if PhysActivity == "Yes" else 0

Fruits = st.sidebar.selectbox(
    "Consumes Fruits",
    ["No", "Yes"]
)
Fruits = 1 if Fruits == "Yes" else 0

Veggies = st.sidebar.selectbox(
    "Consumes Vegetables",
    ["No", "Yes"]
)
Veggies = 1 if Veggies == "Yes" else 0

HvyAlcoholConsump = st.sidebar.selectbox(
    "Heavy Alcohol Consumption",
    ["No", "Yes"]
)
HvyAlcoholConsump = 1 if HvyAlcoholConsump == "Yes" else 0

AnyHealthcare = st.sidebar.selectbox(
    "Healthcare Coverage",
    ["No", "Yes"]
)
AnyHealthcare = 1 if AnyHealthcare == "Yes" else 0

NoDocbcCost = st.sidebar.selectbox(
    "Could Not See Doctor Due To Cost",
    ["No", "Yes"]
)
NoDocbcCost = 1 if NoDocbcCost == "Yes" else 0

health_options = {
    "Excellent": 1,
    "Very Good": 2,
    "Good": 3,
    "Fair": 4,
    "Poor": 5
}

selected_health = st.sidebar.selectbox(
    "General Health",
    list(health_options.keys())
)

GenHlth = health_options[selected_health]

MentHlth = st.sidebar.slider(
    "Mental Health Days (Last 30 Days)",
    0,
    30,
    0
)

PhysHlth = st.sidebar.slider(
    "Physical Health Days (Last 30 Days)",
    0,
    30,
    0
)

DiffWalk = st.sidebar.selectbox(
    "Difficulty Walking",
    ["No", "Yes"]
)
DiffWalk = 1 if DiffWalk == "Yes" else 0

Sex = st.sidebar.selectbox(
    "Gender",
    ["Female", "Male"]
)
Sex = 1 if Sex == "Male" else 0

age_options = {
    "18-24": 1,
    "25-29": 2,
    "30-34": 3,
    "35-39": 4,
    "40-44": 5,
    "45-49": 6,
    "50-54": 7,
    "55-59": 8,
    "60-64": 9,
    "65-69": 10,
    "70-74": 11,
    "75-79": 12,
    "80+": 13
}

selected_age = st.sidebar.selectbox(
    "Age Group",
    list(age_options.keys())
)

Age = age_options[selected_age]

education_options = {
    "Never Attended School": 1,
    "Elementary School": 2,
    "Some High School": 3,
    "High School Graduate": 4,
    "Some College / Technical School": 5,
    "College Graduate": 6
}

selected_education = st.sidebar.selectbox(
    "Education Level",
    list(education_options.keys())
)

Education = education_options[selected_education]

income_options = {
    "Less than $10,000": 1,
    "$10,000 - $15,000": 2,
    "$15,000 - $20,000": 3,
    "$20,000 - $25,000": 4,
    "$25,000 - $35,000": 5,
    "$35,000 - $50,000": 6,
    "$50,000 - $75,000": 7,
    "$75,000+": 8
}

selected_income = st.sidebar.selectbox(
    "Income Range",
    list(income_options.keys())
)

Income = income_options[selected_income]

# PREDICT BUTTON

if st.sidebar.button("Predict Risk"):

    input_data = np.array([[
        HighBP,
        HighChol,
        CholCheck,
        BMI,
        Smoker,
        Stroke,
        HeartDiseaseorAttack,
        PhysActivity,
        Fruits,
        Veggies,
        HvyAlcoholConsump,
        AnyHealthcare,
        NoDocbcCost,
        GenHlth,
        MentHlth,
        PhysHlth,
        DiffWalk,
        Sex,
        Age,
        Education,
        Income
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    labels = {
        0: "No Diabetes",
        1: "Prediabetes",
        2: "Diabetes"
    }

    st.subheader("Prediction Result")

    if prediction == 0:
        st.success(f"✅ {labels[prediction]}")

    elif prediction == 1:
        st.warning(f"⚠️ {labels[prediction]}")

    else:
        st.error(f"🚨 {labels[prediction]}")

# DASHBOARD INFO

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model",
        "XGBoost"
    )

with col2:
    st.metric(
        "Features",
        "21"
    )

with col3:
    st.metric(
        "Target Classes",
        "3"
    )

st.markdown("---")

st.subheader("About This Project")

st.write("""
This project predicts Diabetes Risk using the CDC BRFSS Health Indicators Dataset.

Target Classes:
- No Diabetes
- Prediabetes
- Diabetes

Machine Learning Pipeline:
- Data Cleaning
- StandardScaler
- SMOTE
- XGBoost Classifier

Developed using:
- Python
- Scikit-Learn
- XGBoost
- Streamlit
""")