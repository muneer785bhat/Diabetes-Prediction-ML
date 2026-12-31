
import streamlit as st
import pandas as pd
import joblib
from pathlib import path

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Diabetes Prediction Dashboard",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------
# LOAD MODEL
# --------------------------------
from pathlib import Path
import streamlit as st
import joblib
MODEL_PATH = Path(__file__).resolve().parent / "random_forest_diabetes_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file not found!")
        st.stop()

    try:
        return joblib.load(MODEL_PATH)

    except ModuleNotFoundError as e:
        st.error(f"Missing Python module: {e.name}")
        st.stop()

    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

model = load_model()
# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
}

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #17324d;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

div.stButton > button {
    background-color: #087f8c;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #06636e;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.title("🩺 DiaPredict")

    st.caption("Machine Learning Dashboard")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Prediction", "About Model"]
    )

    st.divider()

    st.info(
        "Educational project using "
        "Random Forest classification."
    )

# --------------------------------
# PREDICTION PAGE
# --------------------------------

if page == "Prediction":

    st.markdown(
        '<div class="main-title">Diabetes Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter the following information '
        'to generate a model prediction.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Patient form
    with st.form("patient_form"):

        st.subheader("Patient Information")

        col1, col2 = st.columns(2)

        with col1:

            pregnancies = st.number_input(
                "Pregnancies",
                min_value=0,
                max_value=20,
                value=2
            )

            glucose = st.number_input(
                "Glucose",
                min_value=0.0,
                value=120.0
            )

            blood_pressure = st.number_input(
                "Blood Pressure",
                min_value=0.0,
                value=70.0
            )

            skin_thickness = st.number_input(
                "Skin Thickness",
                min_value=0.0,
                value=25.0
            )

        with col2:

            insulin = st.number_input(
                "Insulin",
                min_value=0.0,
                value=100.0
            )

            bmi = st.number_input(
                "BMI",
                min_value=0.0,
                value=28.5
            )

            diabetes_pedigree = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                value=0.5
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30
            )

        submit = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    # --------------------------------
    # PREDICTION RESULT
    # --------------------------------

    if submit:

        patient_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree,
            "Age": age
        }])

        prediction = model.predict(patient_data)[0]

        probabilities = model.predict_proba(patient_data)[0]

        positive_probability = probabilities[
            list(model.classes_).index(1)
        ]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:

                st.error("Model Prediction: Positive")

            else:

                st.success("Model Prediction: Negative")

        with col2:

            st.metric(
                "Model estimated probability for class 1",
                f"{positive_probability * 100:.2f}%"
            )

        st.progress(float(positive_probability))

        st.caption(
            "This percentage is a model estimate, "
            "not a clinical diagnosis or validated individual risk."
        )

# --------------------------------
# ABOUT MODEL PAGE
# --------------------------------

elif page == "About Model":

    st.title("About Our Machine Learning Model")

    st.write(
        "This project uses a Random Forest classifier "
        "trained on the Pima Indians Diabetes dataset."
    )

    
    st.subheader("SMOTE Random Forest Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "75.32%")
    col2.metric("Precision", "63.33%")
    col3.metric("Recall", "70.37%")
    col4.metric("F1 Score", "66.67%")
    st.subheader("Dataset Balancing")

    st.write("""
    SMOTE (Synthetic Minority Over-sampling Technique)
    was applied to the training dataset to balance
    the diabetes outcome classes.
""")

    col1, col2 = st.columns(2)

    col1.metric("Before SMOTE", "400 : 214")
    col2.metric("After SMOTE", "400 : 400")
    st.info(
        "This project uses a Random Forest classifier "
"with SMOTE-based training data balancing, "
"trained on the Pima Indians Diabetes dataset."
    )

    st.subheader("Input Features")

    st.write("""
    1. Pregnancies
    2. Glucose
    3. Blood Pressure
    4. Skin Thickness
    5. Insulin
    6. BMI
    7. Diabetes Pedigree Function
    8. Age
    """)

# --------------------------------
# DISCLAIMER
# --------------------------------

st.divider()

st.caption(
    "For educational purposes only. "
    "This application is not a medical diagnostic tool. "
    "Consult a qualified healthcare professional for medical assessment."
)
