import streamlit as st
import pandas as pd
import joblib

# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Insurance Premium Estimator",
    page_icon="💎",
    layout="centered"
)

# ------------------ Custom CSS ------------------
st.markdown("""
    <style>
    .main {
        background-color: #eef2f7;
    }
    .title {
        font-size:42px !important;
        font-weight:800;
        color:#0e4d92;
        text-align:center;
    }
    .subtext {
        text-align:center;
        color:#555;
        font-size:18px;
        margin-bottom:30px;
    }
    .stButton>button {
        background: linear-gradient(to right, #0e4d92, #1f77b4);
        color:white;
        font-size:18px;
        border-radius:12px;
        padding:10px 28px;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------ Title ------------------
st.markdown("<p class='title'>💎 Insurance Premium Estimator</p>", unsafe_allow_html=True)
st.markdown("<p class='subtext'>AI Powered Premium Prediction System</p>", unsafe_allow_html=True)

# ------------------ Load Model & Poly ------------------
model = joblib.load("non_linear_regression_model.pkl")
poly = joblib.load("poly_transform.pkl")


# model = joblib.load(r"C:\Users\Shree\Downloads\non_linear_regression_model.pkl")
# poly = joblib.load(r"C:\Users\Shree\Downloads\poly_transform.pkl")



# ------------------ Layout ------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 25)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=22.0)

with col2:
    children = st.number_input("Children", min_value=0, max_value=10, value=0)
    sex = st.selectbox("Gender", ["Male", "Female"])
    smoker = st.selectbox("Smoker", ["Yes", "No"])

# ------------------ Encoding ------------------
sex = 1 if sex == "Male" else 0
smoker = 1 if smoker == "Yes" else 0

# ------------------ Prediction ------------------
if st.button("🚀 Predict Premium"):
    input_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker]
    })

    # Polynomial transform
    input_poly = poly.transform(input_data)

    # Prediction
    prediction = model.predict(input_poly)[0]

    st.success(f"💰 Estimated Insurance Premium: ₹ {round(prediction, 2)}")
    st.info("Prediction generated using Polynomial Regression (Degree 2)")